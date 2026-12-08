"""Dataset-Builder & Token-Inspektor für versionierte Trainings-Snapshots.

Schreibt kompakte, schnelle `.npy` + `manifest.json` + `vocab.json` Snapshots
nach `X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\datasets\\tokenized\\<snapshot_name>\\`.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .scanner import scan_dataset_folder
from .tokenizer import (
    CANONICAL_VOICES,
    DURATION_STEPS,
    ID_TO_TOKEN,
    STEPS_PER_BEAT,
    TOKEN_TO_ID,
    TOKENIZER_VERSION,
    VOCAB_SIZE,
    VOICE_LABELS_DE,
    get_token_category,
    load_sidecar_yaml,
    tokenize_midi_file,
)


def sanitize_snapshot_name(raw_name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name.strip())
    clean = clean.strip("._-")
    if not clean:
        raise ValueError("Bitte einen gültigen Snapshot-Namen angeben (z. B. own_40_v1).")
    return clean[:64]


def inspect_song_tokens(
    abs_midi_path: str | Path,
    abs_txt_path: str | Path | None = None,
    max_bars: int = 8,
    relative_path_hint: str | None = None,
) -> dict[str, Any]:
    """Tokenisiert einen einzelnen Song für den interaktiven Lern-/Token-Inspektor."""
    midi_path = Path(abs_midi_path)
    if not midi_path.exists():
        raise FileNotFoundError(f"MIDI-Datei nicht gefunden: {midi_path}")

    txt_path = Path(abs_txt_path) if abs_txt_path else midi_path.with_suffix(".txt")
    meta = load_sidecar_yaml(txt_path if txt_path.exists() else None)
    rel_hint = relative_path_hint or str(midi_path)
    tok_song = tokenize_midi_file(midi_path, meta if meta else None, relative_path_hint=rel_hint)

    # Header-Tokens mit kleinen verständlichen Erklärungen anreichern
    header_items = []
    for tok in tok_song.header_tokens:
        header_items.append(
            {
                "token": tok,
                "id": TOKEN_TO_ID.get(tok, TOKEN_TO_ID["UNK"]),
                "category": get_token_category(tok),
            }
        )

    # Takte extrahieren (bis max_bars für übersichtliche Darstellung im Browser)
    bars_preview: list[dict[str, Any]] = []
    header_len = len(tok_song.header_tokens)
    total_bars = len(tok_song.bar_offsets)
    shown_bars = min(total_bars, max(1, min(32, max_bars)))

    for idx in range(shown_bars):
        start_i = tok_song.bar_offsets[idx]
        # Prüfen, ob direkt vor BAR ein SECTION-Token steht
        section_tok = None
        if start_i > header_len and tok_song.all_tokens[start_i - 1].startswith("SECTION_"):
            section_tok = tok_song.all_tokens[start_i - 1]

        if idx + 1 < total_bars:
            end_i = tok_song.bar_offsets[idx + 1]
            if end_i > start_i and tok_song.all_tokens[end_i - 1].startswith("SECTION_"):
                end_i -= 1
        else:
            end_i = len(tok_song.all_tokens)
            if end_i > start_i and tok_song.all_tokens[end_i - 1] == "EOS":
                end_i -= 1

        slice_tokens = tok_song.all_tokens[start_i:end_i]
        # Note-Anzahl in diesem Takt zählen
        bar_note_count = sum(1 for t in slice_tokens if t.startswith(("PITCH_", "DRUM_")))
        bars_preview.append(
            {
                "bar_number": tok_song.bar_numbers[idx],
                "section": section_tok,
                "note_count": bar_note_count,
                "token_count": len(slice_tokens),
                "tokens": [
                    {
                        "token": t,
                        "id": TOKEN_TO_ID.get(t, TOKEN_TO_ID["UNK"]),
                        "category": get_token_category(t),
                    }
                    for t in slice_tokens
                ],
            }
        )

    # Stimmen-Zusammenfassung (wie viele Originalspuren & Noten je kanonischer Stimme)
    voice_groups: dict[str, dict[str, Any]] = {}
    for vm in tok_song.voice_mapping:
        vt = vm["voice_token"]
        grp = voice_groups.setdefault(
            vt,
            {
                "voice_token": vt,
                "voice_label": VOICE_LABELS_DE.get(vt, vt),
                "track_count": 0,
                "note_count": 0,
                "sample_tracks": [],
            },
        )
        grp["track_count"] += 1
        grp["note_count"] += vm["note_count"]
        if len(grp["sample_tracks"]) < 5:
            grp["sample_tracks"].append(vm["track_name"])

    voice_summary = sorted(voice_groups.values(), key=lambda g: g["note_count"], reverse=True)

    avg_tokens_per_bar = round(len(tok_song.body_tokens) / max(1, total_bars), 1)

    return {
        "title": str(meta.get("titel") or midi_path.stem),
        "midi_path": str(midi_path),
        "has_txt": txt_path.exists(),
        "vocab_size": VOCAB_SIZE,
        "steps_per_beat": STEPS_PER_BEAT,
        "total_tokens": len(tok_song.all_tokens),
        "total_notes": tok_song.total_notes,
        "total_bars": total_bars,
        "avg_tokens_per_bar": avg_tokens_per_bar,
        "bpm": round(tok_song.bpm) if tok_song.bpm else None,
        "time_signature": tok_song.time_signature,
        "header_tokens": header_items,
        "voice_summary": voice_summary,
        "voice_mapping": tok_song.voice_mapping,
        "bars_preview": bars_preview,
        "bars_shown": shown_bars,
    }


def build_tokenized_snapshot(
    raw_dir: str | Path,
    tokenized_root: str | Path,
    snapshot_name: str,
    scope: str = "valid",
    val_ratio: float = 0.1,
    seed: int = 42,
    require_txt: bool = False,
) -> dict[str, Any]:
    """Tokenisiert die ausgewählten Songs und speichert einen versionierten Snapshot auf Platte.

    Dateistruktur im Snapshot-Ordner:
      - vocab.json        (Token <-> ID Mapping, feste Tokenizer-Version)
      - manifest.json     (Übersicht, Konfiguration, Metriken, Song-Aufteilung)
      - train.npy         (flaches uint16-Array aller Trainings-Token-IDs)
      - train_index.json  (Start-/End-Offsets, Header-IDs & Takt-Offsets je Song)
      - val.npy           (flaches uint16-Array aller Validierungs-Token-IDs)
      - val_index.json    (Start-/End-Offsets, Header-IDs & Takt-Offsets je Song)
    """
    clean_name = sanitize_snapshot_name(snapshot_name)
    scan = scan_dataset_folder(raw_dir)

    selected: list[dict[str, Any]] = []
    for song in scan["songs"]:
        if song["parse_error"] or song["note_count"] <= 0:
            continue
        if require_txt and not song["has_txt"]:
            continue
        triage = song["triage"]
        review = song["review_status"]
        if scope == "keep":
            if triage != "behalten":
                continue
        elif scope == "reviewed":
            if review != "geprueft" or triage in ("aussortieren", "aussortiert", "discard"):
                continue
        else:  # "valid"
            if triage in ("aussortieren", "aussortiert", "discard"):
                continue
        selected.append(song)

    if len(selected) == 0:
        raise ValueError(
            "Keine passenden Songs für die gewählten Filterkriterien gefunden. "
            "Prüfe Filter (z. B. „Alle gültigen“) und Ordnerpfad."
        )

    # Leak-freier Train/Val-Split nach composition_id
    groups: dict[str, list[dict[str, Any]]] = {}
    for song in selected:
        groups.setdefault(song["id"], []).append(song)

    group_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    clamped_val = max(0.0, min(0.4, float(val_ratio)))
    if len(group_ids) >= 2 and clamped_val > 0:
        val_group_count = max(1, int(round(len(group_ids) * clamped_val)))
        val_group_count = min(val_group_count, len(group_ids) - 1)
    else:
        val_group_count = 0

    val_id_set = set(group_ids[:val_group_count])

    train_tokens_all: list[int] = []
    val_tokens_all: list[int] = []
    train_index: list[dict[str, Any]] = []
    val_index: list[dict[str, Any]] = []
    song_reports: list[dict[str, Any]] = []
    observed_header_tokens: set[str] = set()

    for song in selected:
        midi_path = Path(song["abs_midi_path"])
        txt_path = Path(song["abs_txt_path"]) if song["abs_txt_path"] else None
        meta = load_sidecar_yaml(txt_path)
        tok_song = tokenize_midi_file(midi_path, meta, relative_path_hint=song["relative_midi_path"])
        observed_header_tokens.update(tok_song.header_tokens)
        for t in tok_song.body_tokens:
            if t.startswith("SECTION_"):
                observed_header_tokens.add(t)

        split = "val" if song["id"] in val_id_set else "train"
        target_arr = val_tokens_all if split == "val" else train_tokens_all
        target_idx = val_index if split == "val" else train_index

        start_offset = len(target_arr)
        target_arr.extend(tok_song.token_ids)
        end_offset = len(target_arr)

        header_ids = [TOKEN_TO_ID.get(t, TOKEN_TO_ID["UNK"]) for t in tok_song.header_tokens]

        entry_idx = {
            "composition_id": song["id"],
            "title": song["title"],
            "relative_midi_path": song["relative_midi_path"],
            "genre": song["genre"],
            "type_token": tok_song.type_token,
            "tier_token": tok_song.tier_token,
            "rating": song["rating"],
            "origin": song["origin"],
            "key_token": song["key_token"],
            "start": start_offset,
            "end": end_offset,
            "token_count": len(tok_song.token_ids),
            "bar_count": tok_song.total_bars,
            "note_count": tok_song.total_notes,
            "header_ids": header_ids,
            "bar_offsets": tok_song.bar_offsets,  # relativ zum Song-Start
        }
        target_idx.append(entry_idx)

        song_reports.append(
            {
                "composition_id": song["id"],
                "title": song["title"],
                "relative_midi_path": song["relative_midi_path"],
                "genre": song["genre"],
                "type_token": tok_song.type_token,
                "tier_token": tok_song.tier_token,
                "split": split,
                "token_count": len(tok_song.token_ids),
                "bar_count": tok_song.total_bars,
                "note_count": tok_song.total_notes,
            }
        )

    out_dir = Path(tokenized_root) / clean_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_np = np.array(train_tokens_all, dtype=np.uint16)
    val_np = np.array(val_tokens_all, dtype=np.uint16)
    np.save(out_dir / "train.npy", train_np)
    np.save(out_dir / "val.npy", val_np)

    (out_dir / "train_index.json").write_text(
        json.dumps(train_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "val_index.json").write_text(
        json.dumps(val_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    vocab_payload = {
        "tokenizer_version": TOKENIZER_VERSION,
        "vocab_size": VOCAB_SIZE,
        "steps_per_beat": STEPS_PER_BEAT,
        "duration_steps": DURATION_STEPS,
        "canonical_voices": CANONICAL_VOICES,
        "observed_header_tokens": sorted(observed_header_tokens),
        "token_to_id": TOKEN_TO_ID,
        "id_to_token": {str(k): v for k, v in ID_TO_TOKEN.items()},
    }
    (out_dir / "vocab.json").write_text(
        json.dumps(vocab_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_tokens = len(train_tokens_all) + len(val_tokens_all)
    total_size_bytes = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file())

    manifest = {
        "name": clean_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_version": TOKENIZER_VERSION,
        "vocab_size": VOCAB_SIZE,
        "raw_dir": str(raw_dir),
        "output_dir": str(out_dir),
        "config": {
            "scope": scope,
            "val_ratio": clamped_val,
            "seed": seed,
            "require_txt": require_txt,
        },
        "stats": {
            "total_songs": len(selected),
            "train_songs": len(train_index),
            "val_songs": len(val_index),
            "total_tokens": total_tokens,
            "train_tokens": len(train_tokens_all),
            "val_tokens": len(val_tokens_all),
            "total_notes": sum(s["note_count"] for s in song_reports),
            "total_bars": sum(s["bar_count"] for s in song_reports),
            "avg_tokens_per_song": round(total_tokens / max(1, len(selected))),
            "disk_size_bytes": total_size_bytes,
        },
        "songs": song_reports,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return manifest


def list_snapshots(tokenized_root: str | Path) -> list[dict[str, Any]]:
    root = Path(tokenized_root)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            items.append(data)
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return items


def delete_snapshot(tokenized_root: str | Path, snapshot_name: str) -> bool:
    clean_name = sanitize_snapshot_name(snapshot_name)
    root = Path(tokenized_root).resolve()
    target = (root / clean_name).resolve()
    if root not in target.parents or not target.exists():
        return False
    shutil.rmtree(target)
    return True
