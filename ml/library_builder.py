"""Multi-Core Dataset-Builder mit Transpositions-Deduplizierung & Live-Fortschritt.

Schafft sowohl kleine kuratierte Ordner (47 OWN-COMPOSITIONS mit `.txt`) als auch
riesige Library-Sammlungen (38.252+ LIBRARY-MIDI ohne `.txt`) in Sekunden bis unter 1 Minute
auf allen CPU-Kernen — und schreibt exakt dasselbe `.npy` + `manifest.json`-Snapshot-Format.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import ML_DIR, REPO_ROOT
from .dataset_builder import sanitize_snapshot_name
from .library_analyzer import (
    compute_music_fingerprints,
    compute_phrase_group_id,
    infer_genre_from_path,
)
from .tokenizer import (
    CANONICAL_VOICES,
    DURATION_STEPS,
    ID_TO_TOKEN,
    STEPS_PER_BEAT,
    TOKEN_TO_ID,
    VOCAB_SIZE,
    load_sidecar_yaml,
    tokenize_midi_file,
)


def _extract_fingerprint_events_from_tokens(tokens: list[str]) -> list[tuple[int, str, int, int, bool]]:
    """Extrahiert (abs_step, voice, pitch, dur_step, is_drum) direkt aus der REMI+-Token-Sequenz."""
    events: list[tuple[int, str, int, int, bool]] = []
    bar_idx = -1
    cur_pos = 0
    cur_voice = "VOICE_KEYS_PIANO"
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "BAR":
            bar_idx += 1
            cur_pos = 0
        elif tok.startswith("POS_"):
            try:
                cur_pos = int(tok.split("_", 1)[1])
            except ValueError:
                pass
        elif tok.startswith("VOICE_"):
            cur_voice = tok
        elif tok.startswith(("PITCH_", "DRUM_")):
            is_drum = tok.startswith("DRUM_")
            try:
                pitch = int(tok.split("_", 1)[1])
            except ValueError:
                i += 1
                continue
            dur_step = 6
            if i + 1 < n and tokens[i + 1].startswith("VEL_"):
                i += 1
            if i + 1 < n and tokens[i + 1].startswith("DUR_"):
                try:
                    dur_step = int(tokens[i + 1].split("_", 1)[1])
                except ValueError:
                    pass
                i += 1
            abs_step = max(0, bar_idx) * 48 + cur_pos
            events.append((abs_step, "VOICE_DRUMS_PERC" if is_drum else cur_voice, pitch, dur_step, is_drum))
        i += 1
    return events


def _process_midi_chunk(
    chunk: list[tuple[str, str | None, str, str, int, bool]],
) -> list[dict[str, Any]]:
    """Top-Level Worker-Funktion für Windows ProcessPoolExecutor (muss picklebar sein!).

    Jedes Element in `chunk`: (abs_midi, abs_txt_or_none, rel_midi, scope, min_notes, require_txt)
    """
    results: list[dict[str, Any]] = []
    for abs_midi, abs_txt, rel_midi, scope, min_notes, require_txt in chunk:
        midi_path = Path(abs_midi)
        txt_path = Path(abs_txt) if abs_txt else None
        has_txt = bool(txt_path and txt_path.exists())

        if require_txt and not has_txt:
            results.append({"status": "filtered"})
            continue

        meta = load_sidecar_yaml(txt_path) if has_txt else {}
        if has_txt:
            triage = str(meta.get("bearbeitungsstatus") or "offen").strip().lower()
            review = str(meta.get("pruefstatus") or "offen").strip().lower()
            if triage in ("aussortieren", "aussortiert", "discard"):
                results.append({"status": "filtered"})
                continue
            if scope == "keep" and triage != "behalten":
                results.append({"status": "filtered"})
                continue
            if scope == "reviewed" and review != "geprueft":
                results.append({"status": "filtered"})
                continue

        try:
            tok_song = tokenize_midi_file(
                midi_path,
                meta if has_txt else None,
                relative_path_hint=rel_midi,
            )
        except Exception:
            results.append({"status": "error"})
            continue

        if tok_song.total_notes < min_notes or tok_song.total_bars < 1 or len(tok_song.token_ids) < 12:
            results.append({"status": "short"})
            continue

        fp_events = _extract_fingerprint_events_from_tokens(tok_song.all_tokens)
        exact_h, transp_h = compute_music_fingerprints(fp_events)

        comp_id = str(meta.get("composition_id") or "").strip() if has_txt else ""
        group_id = comp_id if comp_id else compute_phrase_group_id(rel_midi)

        genre = str(meta.get("hauptstil") or "").strip() if has_txt else infer_genre_from_path(rel_midi)
        header_ids = [TOKEN_TO_ID.get(t, TOKEN_TO_ID["UNK"]) for t in tok_song.header_tokens]
        key_tok = next((t for t in tok_song.header_tokens if t.startswith("KEY_")), "KEY_UNKNOWN")
        rating_raw = meta.get("meine_bewertung") if has_txt else None
        rating = int(rating_raw) if isinstance(rating_raw, (int, float)) else None
        origin = str(meta.get("herkunft") or ("eigenkomposition" if has_txt else "library"))

        token_bytes = np.array(tok_song.token_ids, dtype=np.uint16).tobytes()

        results.append(
            {
                "status": "ok",
                "group_id": group_id,
                "title": str(meta.get("titel") or midi_path.stem) if has_txt else midi_path.stem,
                "relative_midi_path": rel_midi,
                "genre": genre or "Orchestral",
                "rating": rating,
                "origin": origin,
                "key_token": key_tok,
                "exact_hash": exact_h,
                "transp_hash": transp_h,
                "token_bytes": token_bytes,
                "token_count": len(tok_song.token_ids),
                "bar_count": tok_song.total_bars,
                "note_count": tok_song.total_notes,
                "header_ids": header_ids,
                "bar_offsets": tok_song.bar_offsets,
            }
        )
    return results


def build_snapshot_multicore(
    *,
    raw_dir: str | Path,
    tokenized_root: str | Path,
    snapshot_name: str,
    scope: str = "valid",
    val_ratio: float = 0.1,
    seed: int = 42,
    require_txt: bool = False,
    dedupe_mode: str = "transposition",  # transposition | exact | none
    min_notes: int = 8,
    max_workers: int | None = None,
    progress_cb: Any = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Multi-Core Snapshot-Builder für sowohl kleine als auch 38.000+ Library-Ordner."""
    t0 = time.time()
    clean_name = sanitize_snapshot_name(snapshot_name)
    root = Path(raw_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Ordner nicht gefunden: {root}")

    if progress_cb:
        progress_cb({"stage": "scanning", "message": "Sammle MIDI-Dateien…"})

    midi_files: dict[tuple[str, str], str] = {}
    txt_files: dict[tuple[str, str], str] = {}
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = [d for d in dirnames if not d.startswith("_") and not d.startswith(".")]
        for fname in filenames:
            low = fname.lower()
            if low.endswith(".mid") or low.endswith(".midi"):
                stem = low[:-4] if low.endswith(".mid") else low[:-5]
                midi_files[(dirpath, stem)] = os.path.join(dirpath, fname)
            elif low.endswith(".txt"):
                txt_files[(dirpath, low[:-4])] = os.path.join(dirpath, fname)

    root_prefix = root_str.rstrip("\\/") + os.sep
    prefix_len = len(root_prefix)
    all_tasks: list[tuple[str, str | None, str, str, int, bool]] = []
    for k, mp_str in sorted(midi_files.items(), key=lambda kv: kv[1].lower()):
        tp_str = txt_files.get(k)
        rel_native = mp_str[prefix_len:] if mp_str.startswith(root_prefix) else os.path.relpath(mp_str, root_str)
        rel = rel_native.replace("\\", "/")
        all_tasks.append((mp_str, tp_str, rel, scope, max(1, int(min_notes)), bool(require_txt)))

    total_files = len(all_tasks)
    if total_files == 0:
        raise ValueError(f"Keine .mid-Dateien gefunden unter: {root}")

    cpu_cnt = os.cpu_count() or 4
    workers = max_workers if max_workers is not None else min(12, max(1, cpu_cnt - 2))
    # Bei kleinen Ordnern (< 120 Dateien) kein Prozess-Start-Overhead nötig
    use_pool = total_files >= 120 and workers > 1
    chunk_size = 160 if use_pool else total_files
    chunks = [all_tasks[i : i + chunk_size] for i in range(0, total_files, chunk_size)]

    processed = 0
    kept_items: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    seen_transp: set[str] = set()

    skipped_exact = 0
    skipped_transp = 0
    skipped_short = 0
    skipped_filtered = 0
    skipped_errors = 0
    genre_kept: Counter[str] = Counter()

    def _consume_batch(batch_res: list[dict[str, Any]]) -> None:
        nonlocal processed, skipped_exact, skipped_transp, skipped_short, skipped_filtered, skipped_errors
        for item in batch_res:
            processed += 1
            st = item["status"]
            if st == "filtered":
                skipped_filtered += 1
                continue
            if st == "short":
                skipped_short += 1
                continue
            if st == "error":
                skipped_errors += 1
                continue

            ex_h = item["exact_hash"]
            tr_h = item["transp_hash"]

            if dedupe_mode in ("exact", "transposition"):
                if ex_h in seen_exact:
                    skipped_exact += 1
                    continue
                seen_exact.add(ex_h)

            if dedupe_mode == "transposition":
                if tr_h in seen_transp:
                    skipped_transp += 1
                    continue
                seen_transp.add(tr_h)

            genre_kept[item["genre"]] += 1
            kept_items.append(item)

        if progress_cb:
            elapsed = time.time() - t0
            rate = processed / max(0.05, elapsed)
            eta = (total_files - processed) / max(0.1, rate)
            progress_cb(
                {
                    "stage": "tokenizing",
                    "processed": processed,
                    "total_files": total_files,
                    "kept_songs": len(kept_items),
                    "skipped_exact_dupes": skipped_exact,
                    "skipped_transp_dupes": skipped_transp,
                    "skipped_short": skipped_short,
                    "skipped_filtered": skipped_filtered,
                    "skipped_errors": skipped_errors,
                    "elapsed_sec": round(elapsed, 1),
                    "eta_sec": round(eta, 1),
                    "files_per_sec": round(rate, 1),
                    "message": f"Verarbeite & dedupliziere ({processed:,} / {total_files:,})…",
                }
            )

    if use_pool:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch_res in pool.map(_process_midi_chunk, chunks):
                if cancel_event and cancel_event.is_set():
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError("Dataset-Bau vom Benutzer abgebrochen.")
                _consume_batch(batch_res)
    else:
        for ch in chunks:
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Dataset-Bau vom Benutzer abgebrochen.")
            _consume_batch(_process_midi_chunk(ch))

    if len(kept_items) == 0:
        raise ValueError(
            "Nach Filterung blieben 0 Songs übrig. Prüfe Mindest-Noten-Filter oder „Nur mit .txt“."
        )

    if progress_cb:
        progress_cb({"stage": "saving", "message": f"Schreibe Snapshot „{clean_name}“ auf Festplatte…"})

    # Leak-freier Train/Val-Split nach Phrasen-Gruppe (`group_id`)
    group_ids = sorted({item["group_id"] for item in kept_items})
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    clamped_val = max(0.0, min(0.4, float(val_ratio)))
    if len(group_ids) >= 2 and clamped_val > 0:
        val_group_count = max(1, int(round(len(group_ids) * clamped_val)))
        val_group_count = min(val_group_count, len(group_ids) - 1)
    else:
        val_group_count = 0

    val_id_set = set(group_ids[:val_group_count])

    train_chunks_np: list[np.ndarray] = []
    val_chunks_np: list[np.ndarray] = []
    train_offset = 0
    val_offset = 0
    train_index: list[dict[str, Any]] = []
    val_index: list[dict[str, Any]] = []
    song_reports_sample: list[dict[str, Any]] = []

    total_notes = 0
    total_bars = 0

    for item in kept_items:
        arr = np.frombuffer(item["token_bytes"], dtype=np.uint16)
        tok_cnt = int(arr.size)
        is_val = item["group_id"] in val_id_set

        if is_val:
            start_off = val_offset
            val_offset += tok_cnt
            val_chunks_np.append(arr)
            target_idx = val_index
            split_name = "val"
        else:
            start_off = train_offset
            train_offset += tok_cnt
            train_chunks_np.append(arr)
            target_idx = train_index
            split_name = "train"

        total_notes += item["note_count"]
        total_bars += item["bar_count"]

        target_idx.append(
            {
                "composition_id": item["group_id"],
                "title": item["title"],
                "relative_midi_path": item["relative_midi_path"],
                "genre": item["genre"],
                "rating": item["rating"],
                "origin": item["origin"],
                "key_token": item["key_token"],
                "start": start_off,
                "end": start_off + tok_cnt,
                "token_count": tok_cnt,
                "bar_count": item["bar_count"],
                "note_count": item["note_count"],
                "header_ids": item["header_ids"],
                "bar_offsets": item["bar_offsets"],
            }
        )

        if len(song_reports_sample) < 200:
            song_reports_sample.append(
                {
                    "composition_id": item["group_id"],
                    "title": item["title"],
                    "relative_midi_path": item["relative_midi_path"],
                    "genre": item["genre"],
                    "split": split_name,
                    "token_count": tok_cnt,
                    "bar_count": item["bar_count"],
                    "note_count": item["note_count"],
                }
            )

    train_np = np.concatenate(train_chunks_np) if train_chunks_np else np.empty(0, dtype=np.uint16)
    val_np = np.concatenate(val_chunks_np) if val_chunks_np else np.empty(0, dtype=np.uint16)

    out_dir = Path(tokenized_root) / clean_name
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "train.npy", train_np)
    np.save(out_dir / "val.npy", val_np)
    (out_dir / "train_index.json").write_text(json.dumps(train_index, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_index.json").write_text(json.dumps(val_index, ensure_ascii=False), encoding="utf-8")

    vocab_payload = {
        "tokenizer_version": "remi_plus_v1",
        "vocab_size": VOCAB_SIZE,
        "steps_per_beat": STEPS_PER_BEAT,
        "duration_steps": DURATION_STEPS,
        "canonical_voices": CANONICAL_VOICES,
        "token_to_id": TOKEN_TO_ID,
        "id_to_token": {str(k): v for k, v in ID_TO_TOKEN.items()},
    }
    (out_dir / "vocab.json").write_text(json.dumps(vocab_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    total_tokens = int(train_np.size + val_np.size)
    total_size_bytes = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file())
    elapsed_total = round(time.time() - t0, 1)

    manifest = {
        "name": clean_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_version": "remi_plus_v1",
        "vocab_size": VOCAB_SIZE,
        "raw_dir": str(raw_dir),
        "output_dir": str(out_dir),
        "config": {
            "scope": scope,
            "val_ratio": clamped_val,
            "seed": seed,
            "require_txt": require_txt,
            "dedupe_mode": dedupe_mode,
            "min_notes": min_notes,
        },
        "stats": {
            "source_files_scanned": total_files,
            "total_songs": len(kept_items),
            "train_songs": len(train_index),
            "val_songs": len(val_index),
            "total_tokens": total_tokens,
            "train_tokens": int(train_np.size),
            "val_tokens": int(val_np.size),
            "total_notes": total_notes,
            "total_bars": total_bars,
            "avg_tokens_per_song": round(total_tokens / max(1, len(kept_items))),
            "disk_size_bytes": total_size_bytes,
            "build_time_sec": elapsed_total,
            "skipped_exact_dupes": skipped_exact,
            "skipped_transp_dupes": skipped_transp,
            "skipped_short": skipped_short,
            "skipped_errors": skipped_errors,
            "genre_counts": dict(genre_kept.most_common(12)),
        },
        "songs": song_reports_sample,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


_BUILD_STATE_DIR = ML_DIR / ".build_jobs"


def _atomic_write_json(
    path: Path, payload: dict[str, Any], *, best_effort: bool = False
) -> None:
    """Schreibt JSON Windows-sicher (mit Retry bei kurzzeitigem Poller-/AV-Lock)."""
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        last_err: OSError | None = None
        for attempt in range(15):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 + min(0.08, attempt * 0.01))
        # Fallback unter Windows: direkt überschreiben, falls Handle kurz gesperrt war
        for attempt in range(5):
            try:
                path.write_text(text, encoding="utf-8")
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.03 * (attempt + 1))
        if not best_effort and last_err is not None:
            raise last_err
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        if not best_effort:
            raise


class AsyncDatasetBuildManager:
    """Verwaltet genau einen laufenden Multi-Core Dataset-Build als sauberen Subprozess.

    Vorteil unter Windows: Die 10-12 ProcessPoolExecutor-Worker starten blitzschnell ohne
    uvicorn/PyTorch-Ballast, und Speicher wird nach dem Bau zu 100 % freigegeben.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._status_file = _BUILD_STATE_DIR / "status.json"
        self._cancel_file = _BUILD_STATE_DIR / "cancel.signal"
        self._job_file = _BUILD_STATE_DIR / "job.json"
        self._last_status: dict[str, Any] | None = None

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get_status(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "is_running": False,
            "stage": "idle",
            "snapshot_name": None,
            "processed": 0,
            "total_files": 0,
            "kept_songs": 0,
            "skipped_exact_dupes": 0,
            "skipped_transp_dupes": 0,
            "skipped_short": 0,
            "skipped_filtered": 0,
            "skipped_errors": 0,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "files_per_sec": 0.0,
            "message": "",
            "error": None,
            "result": None,
        }
        if self._last_status is not None:
            default_state.update(self._last_status)
        if self._status_file.exists():
            try:
                data = json.loads(self._status_file.read_text(encoding="utf-8"))
                default_state.update(data)
                self._last_status = dict(default_state)
            except Exception:
                pass
        alive = self._is_alive()
        if not alive and default_state.get("is_running"):
            default_state["is_running"] = False
            if default_state.get("stage") not in ("completed", "cancelled", "failed"):
                default_state["stage"] = "failed"
                default_state["error"] = "Build-Prozess wurde unerwartet beendet."
        return default_state

    def cancel(self) -> dict[str, Any]:
        _BUILD_STATE_DIR.mkdir(parents=True, exist_ok=True)
        self._cancel_file.write_text("cancel", encoding="utf-8")
        return {"cancelling": True}

    def start(self, **kwargs: Any) -> dict[str, Any]:
        if self._is_alive():
            raise RuntimeError("Es läuft bereits ein Dataset-Build.")

        _BUILD_STATE_DIR.mkdir(parents=True, exist_ok=True)
        if self._cancel_file.exists():
            self._cancel_file.unlink()

        job_payload = {
            "raw_dir": str(kwargs["raw_dir"]),
            "tokenized_root": str(kwargs["tokenized_root"]),
            "snapshot_name": str(kwargs["snapshot_name"]),
            "scope": str(kwargs.get("scope", "valid")),
            "val_ratio": float(kwargs.get("val_ratio", 0.1)),
            "seed": int(kwargs.get("seed", 42)),
            "require_txt": bool(kwargs.get("require_txt", False)),
            "dedupe_mode": str(kwargs.get("dedupe_mode", "transposition")),
            "min_notes": int(kwargs.get("min_notes", 8)),
        }
        _atomic_write_json(self._job_file, job_payload)

        init_status = {
            "is_running": True,
            "stage": "starting",
            "snapshot_name": job_payload["snapshot_name"],
            "processed": 0,
            "total_files": 0,
            "kept_songs": 0,
            "skipped_exact_dupes": 0,
            "skipped_transp_dupes": 0,
            "skipped_short": 0,
            "skipped_filtered": 0,
            "skipped_errors": 0,
            "elapsed_sec": 0.0,
            "eta_sec": None,
            "files_per_sec": 0.0,
            "message": "Starte Multi-Core Dataset-Build…",
            "error": None,
            "result": None,
        }
        _atomic_write_json(self._status_file, init_status)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(REPO_ROOT)

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ml.library_builder",
                "--job-file",
                str(self._job_file),
                "--status-file",
                str(self._status_file),
                "--cancel-file",
                str(self._cancel_file),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=creationflags,
        )
        return self.get_status()


DATASET_BUILD_MANAGER = AsyncDatasetBuildManager()


def _run_cli_job(job_file: Path, status_file: Path, cancel_file: Path) -> None:
    job = json.loads(job_file.read_text(encoding="utf-8"))
    state: dict[str, Any] = {
        "is_running": True,
        "stage": "starting",
        "snapshot_name": job.get("snapshot_name"),
        "processed": 0,
        "total_files": 0,
        "kept_songs": 0,
        "skipped_exact_dupes": 0,
        "skipped_transp_dupes": 0,
        "skipped_short": 0,
        "skipped_filtered": 0,
        "skipped_errors": 0,
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "files_per_sec": 0.0,
        "message": "Starte Multi-Core Dataset-Build…",
        "error": None,
        "result": None,
    }
    cancel_evt = threading.Event()
    last_write_ts = 0.0
    last_stage = state["stage"]

    def _on_progress(patch: dict[str, Any]) -> None:
        nonlocal last_write_ts, last_stage
        if cancel_file.exists():
            cancel_evt.set()
        state.update(patch)
        now = time.monotonic()
        stage_changed = state.get("stage") != last_stage
        if stage_changed or (now - last_write_ts) >= 0.35:
            last_write_ts = now
            last_stage = state.get("stage")
            # Status-Fortschritt darf den Build unter Windows niemals abbrechen
            _atomic_write_json(status_file, state, best_effort=True)

    try:
        manifest = build_snapshot_multicore(
            progress_cb=_on_progress,
            cancel_event=cancel_evt,
            **job,
        )
        state.update(
            {
                "is_running": False,
                "stage": "completed",
                "message": f"Snapshot „{manifest['name']}“ erfolgreich erstellt!",
                "eta_sec": 0.0,
                "result": manifest,
            }
        )
        _atomic_write_json(status_file, state)
    except Exception as exc:
        state.update(
            {
                "is_running": False,
                "stage": "cancelled" if cancel_evt.is_set() else "failed",
                "error": str(exc),
                "message": str(exc),
            }
        )
        _atomic_write_json(status_file, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Core MIDI Dataset Builder")
    parser.add_argument("--job-file", required=True)
    parser.add_argument("--status-file", required=True)
    parser.add_argument("--cancel-file", required=True)
    args = parser.parse_args()
    _run_cli_job(Path(args.job_file), Path(args.status_file), Path(args.cancel_file))
