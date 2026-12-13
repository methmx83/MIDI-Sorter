"""MIDI-Generator v3 für trainierte Auftakt-AI-MIDI Transformer-Checkpoints.

Lädt `best.pt` / `latest.pt` direkt in bf16 auf der GPU (RTX 5090), baut aus Genre,
Moods, Tonart, Tempo, Taktart und Besetzung eine saubere Bedingungs-Kopfzeile (oder
baut einen hochgeladenen Start-Seed optional zum Mehrspur-Kit aus), generiert mit
vektorisiertem CPU-Sampling + KV-Cache blitzschnell und wählt auf Wunsch automatisch
den musikalisch stärksten Kandidaten („Beste aus 3“) aus.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mido
import numpy as np
import torch
import torch.nn.functional as F

from .config import ML_DIR, load_workspace_config
from .model import MidiTransformer, ModelConfig
from .tokenizer import (
    CANONICAL_GENRES,
    CANONICAL_HAS_VOICES,
    CANONICAL_KEYS,
    CANONICAL_MOODS,
    CANONICAL_SECTIONS,
    CANONICAL_TEMPOS,
    CANONICAL_TIERS,
    CANONICAL_TIMESIGS,
    CANONICAL_TYPES,
    CANONICAL_VOICES,
    TIER_LABELS_DE,
    TONIC_NAMES,
    TYPE_LABELS_DE,
    VOICE_LABELS_DE,
    VOICE_TO_HAS_TOKEN,
    detokenize_to_midi,
    load_sidecar_yaml,
    normalize_tempo_token,
    tokenize_midi_file,
)

# 1-Slot-Cache für den zuletzt geladenen Checkpoint (blitzschnelle Folge-Generierungen!)
_MODEL_CACHE: dict[str, Any] = {
    "path": None,
    "mtime_ns": None,
    "model": None,
    "device": None,
    "use_bf16": False,
    "token_to_id": None,
    "id_to_token": None,
    "observed_header_tokens": None,
    "tokenizer_version": "remi_plus_v1",
    "step": 0,
    "best_val_loss": None,
}

# Genres, bei denen Auto-Kit im „Auto“-Modus gern Drums dazunehmen darf
_GROOVE_DRUM_GENRES = {
    "GENRE_TRAP",
    "GENRE_HIP_HOP",
    "GENRE_RNB_SOUL",
    "GENRE_ELECTRONIC",
    "GENRE_ROCK_METAL",
    "GENRE_POP",
}

_HEADER_COUNTS_CACHE_FILE = ML_DIR / ".torch_cache" / "header_token_counts_cache.json"
_HEADER_COUNTS_MEM: dict[str, tuple[int, dict[str, int]]] = {}


def _load_checkpoint_cached(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {ckpt_path}")

    mtime_ns = ckpt_path.stat().st_mtime_ns
    if _MODEL_CACHE["path"] == str(ckpt_path) and _MODEL_CACHE["mtime_ns"] == mtime_ns:
        return _MODEL_CACHE

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = MidiTransformer(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    if use_bf16:
        # Direkt in bf16 halten: spart ~50 % VRAM-Bandbreite und ~65 fp32->bf16 Casts pro Token!
        model.to(device=device, dtype=torch.bfloat16)
    else:
        model.to(device=device)
    model.eval()

    vocab = ckpt["vocab"]
    token_to_id: dict[str, int] = vocab["token_to_id"]
    id_to_token: dict[int, str] = {int(k): v for k, v in vocab["id_to_token"].items()}
    raw_obs = vocab.get("observed_header_tokens")
    observed_header_tokens = set(raw_obs) if isinstance(raw_obs, list) and len(raw_obs) > 0 else None

    _MODEL_CACHE.update(
        {
            "path": str(ckpt_path),
            "mtime_ns": mtime_ns,
            "model": model,
            "device": device,
            "use_bf16": use_bf16,
            "token_to_id": token_to_id,
            "id_to_token": id_to_token,
            "observed_header_tokens": observed_header_tokens,
            "tokenizer_version": str(vocab.get("tokenizer_version") or "remi_plus_v1"),
            "step": int(ckpt.get("step", 0)),
            "best_val_loss": ckpt.get("best_val_loss"),
        }
    )
    return _MODEL_CACHE


def _scale_pitch_classes_for_key(key_token: str) -> set[int] | None:
    """Gibt die erlaubten Halbtonklassen (0..11) für eine Dur- oder natürliche Moll-Tonart zurück."""
    if not key_token.startswith("KEY_"):
        return None
    parts = key_token.split("_")
    if len(parts) != 3:
        return None
    tonic_str, mode = parts[1], parts[2]
    if tonic_str not in TONIC_NAMES:
        return None
    root = TONIC_NAMES.index(tonic_str)
    if mode == "MAJ":
        intervals = (0, 2, 4, 5, 7, 9, 11)
    elif mode == "MIN":
        intervals = (0, 2, 3, 5, 7, 8, 10)
    else:
        return None
    return {(root + iv) % 12 for iv in intervals}


def _harmonic_minor_pitch_classes(key_token: str) -> set[int] | None:
    base = _scale_pitch_classes_for_key(key_token)
    if base is None:
        return None
    if key_token.endswith("_MIN"):
        tonic_str = key_token.split("_")[1]
        if tonic_str in TONIC_NAMES:
            root = TONIC_NAMES.index(tonic_str)
            return set(base) | {(root + 11) % 12}
    return base


def _sample_next_token_fast(
    logits_cpu: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    base_forbidden_mask: torch.Tensor | None = None,
    extra_forbidden_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    penalize_ids: list[int] | None = None,
    logit_biases: dict[int, float] | None = None,
    rng_gen: torch.Generator | None = None,
) -> int:
    """Vektorisiertes CPU-Sampling über den 546-Token-Vektor (0 zusätzliche CUDA-Kernels!)."""
    logits = logits_cpu.clone()
    vocab_n = logits.size(0)

    # Sanfte Repetition Penalty (nur auf kürzlich gespielte Tonhöhen, vektorisiert)
    if repetition_penalty > 1.0 and penalize_ids:
        uniq = [pid for pid in set(penalize_ids) if 0 <= pid < vocab_n]
        if uniq:
            idx = torch.tensor(uniq, dtype=torch.long)
            vals = logits[idx]
            logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

    if logit_biases:
        b_ids = [tid for tid in logit_biases.keys() if 0 <= tid < vocab_n]
        if b_ids:
            idx = torch.tensor(b_ids, dtype=torch.long)
            deltas = torch.tensor([float(logit_biases[tid]) for tid in b_ids], dtype=logits.dtype)
            logits[idx] += deltas

    if base_forbidden_mask is not None:
        logits.masked_fill_(base_forbidden_mask, -float("inf"))

    if extra_forbidden_ids:
        valid_f = [fid for fid in extra_forbidden_ids if 0 <= fid < vocab_n]
        if valid_f:
            logits[torch.tensor(valid_f, dtype=torch.long)] = -float("inf")

    if not torch.isfinite(logits).any():
        return 2  # EOS-Sicherheitsnetz

    temp = max(0.05, float(temperature))
    logits.div_(temp)

    if 0 < top_k < vocab_n:
        vals, _ = torch.topk(logits, top_k)
        cutoff = vals[-1]
        if torch.isfinite(cutoff):
            logits.masked_fill_(logits < cutoff, -float("inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        logits[sorted_indices[remove_mask]] = -float("inf")

    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1, generator=rng_gen).item())


def get_trained_tokens_by_run(runs: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Liest blitzschnell (ohne 1,3-GB-.pt zu laden) die trainierten Header-Tokens je Run aus vocab.json."""
    result: dict[str, list[str]] = {}
    for run in runs:
        run_name = str(run.get("run_name") or "")
        cfg = run.get("config") or {}
        snap_dir = cfg.get("snapshot_dir")
        if not run_name or not snap_dir:
            continue
        vocab_path = Path(str(snap_dir)) / "vocab.json"
        if not vocab_path.exists():
            continue
        try:
            vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
            obs = vocab_data.get("observed_header_tokens")
            if isinstance(obs, list) and obs:
                result[run_name] = [str(t) for t in obs]
        except Exception:
            continue
    return result


def _load_disk_header_counts_cache() -> dict[str, Any]:
    if _HEADER_COUNTS_CACHE_FILE.exists():
        try:
            return json.loads(_HEADER_COUNTS_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_disk_header_counts_cache(cache_obj: dict[str, Any]) -> None:
    try:
        _HEADER_COUNTS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _HEADER_COUNTS_CACHE_FILE.write_text(
            json.dumps(cache_obj, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass


def _count_snapshot_header_tokens(snapshot_dir: Path) -> dict[str, int]:
    """Zählt einmalig pro Snapshot die Trainings-Songs je MOOD_*, GENRE_*, TYPE_*, TIER_* (mit Disk-Cache)."""
    train_idx_path = snapshot_dir / "train_index.json"
    vocab_path = snapshot_dir / "vocab.json"
    if not train_idx_path.exists() or not vocab_path.exists():
        return {}

    key = str(snapshot_dir.resolve())
    mtime_ns = train_idx_path.stat().st_mtime_ns
    cached_mem = _HEADER_COUNTS_MEM.get(key)
    if cached_mem and cached_mem[0] == mtime_ns:
        return cached_mem[1]

    disk_cache = _load_disk_header_counts_cache()
    disk_entry = disk_cache.get(key)
    if isinstance(disk_entry, dict) and disk_entry.get("mtime_ns") == mtime_ns and isinstance(disk_entry.get("counts"), dict):
        counts = {str(k): int(v) for k, v in disk_entry["counts"].items()}
        _HEADER_COUNTS_MEM[key] = (mtime_ns, counts)
        return counts

    try:
        vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
        id_to_tok = {int(k): str(v) for k, v in vocab_data.get("id_to_token", {}).items()}
        raw_text = train_idx_path.read_text(encoding="utf-8")
        train_idx = json.loads(raw_text)
        cnt: Counter[str] = Counter()
        for song in train_idx:
            for hid in song.get("header_ids") or []:
                tok = id_to_tok.get(int(hid), "")
                if tok.startswith(("MOOD_", "GENRE_", "TYPE_", "TIER_")):
                    cnt[tok] += 1
        counts = dict(cnt)
        _HEADER_COUNTS_MEM[key] = (mtime_ns, counts)
        disk_cache[key] = {"mtime_ns": mtime_ns, "counts": counts}
        _save_disk_header_counts_cache(disk_cache)
        return counts
    except Exception:
        return {}


def get_header_token_counts_by_run(runs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Liefert je Run die Trainings-Song-Anzahl für Moods, Genres & Typen (blitzschnell gecacht)."""
    result: dict[str, dict[str, int]] = {}
    for run in runs:
        run_name = str(run.get("run_name") or "")
        cfg = run.get("config") or {}
        snap_dir = cfg.get("snapshot_dir")
        if not run_name or not snap_dir:
            continue
        counts = _count_snapshot_header_tokens(Path(str(snap_dir)))
        if counts:
            result[run_name] = counts
    return result


def _bar_grid_for_timesig(ts_token: str) -> tuple[int, set[int], int]:
    """Liefert (bar_max_pos_steps, strong_chord_positions, min_melodic_positions) für eine Taktart."""
    if ts_token == "TIMESIG_3_4":
        return 36, {0}, 2
    if ts_token == "TIMESIG_6_8":
        return 36, {0, 18}, 3
    if ts_token == "TIMESIG_2_4":
        return 24, {0}, 2
    if ts_token == "TIMESIG_5_4":
        return 60, {0, 24, 36}, 3
    if ts_token == "TIMESIG_7_8":
        return 42, {0, 18, 24}, 3
    # Standard: 4/4 (48 Schritte bei 12 Schritten/Viertel)
    return 48, {0, 24}, 3


def _safe_filename_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())
    return slug.strip("_")[:32] or "midi"


def get_generation_options() -> dict[str, Any]:
    """Liefert alle wählbaren Prompt-Optionen für das Generieren-UI."""
    return {
        "types": [
            {"token": t, "label": TYPE_LABELS_DE.get(t, t)}
            for t in CANONICAL_TYPES
        ],
        "tiers": [
            {"token": t, "label": TIER_LABELS_DE.get(t, t)}
            for t in CANONICAL_TIERS
        ],
        "genres": [
            {"token": g, "label": g.replace("GENRE_", "").replace("_", " ").title()}
            for g in CANONICAL_GENRES
        ],
        "moods": [
            {"token": m, "label": m.replace("MOOD_", "").replace("_", " ").title()}
            for m in CANONICAL_MOODS
        ],
        "keys": [
            {
                "token": k,
                "label": _format_key_label(k),
            }
            for k in CANONICAL_KEYS
            if k != "KEY_PERCUSSION"
        ],
        "tempos": [int(t.split("_")[1]) for t in CANONICAL_TEMPOS if t != "TEMPO_UNKNOWN"],
        "time_signatures": [
            {"token": ts, "label": ts.replace("TIMESIG_", "").replace("_", "/")}
            for ts in CANONICAL_TIMESIGS
            if ts != "TIMESIG_OTHER"
        ],
        "sections": [
            {"token": s, "label": s.replace("SECTION_", "").title()}
            for s in CANONICAL_SECTIONS
        ],
        "voices": [
            {"token": v, "label": VOICE_LABELS_DE.get(v, v)}
            for v in CANONICAL_VOICES
        ],
    }


def _format_key_label(key_token: str) -> str:
    return (
        key_token.replace("KEY_", "")
        .replace("_MAJ", " Major")
        .replace("_MIN", " Minor")
        .replace("CS ", "C# ")
        .replace("DS ", "D# ")
        .replace("FS ", "F# ")
        .replace("GS ", "G# ")
        .replace("AS ", "A# ")
        .replace("_", " ")
    )


def save_uploaded_seed_midi(
    filename: str, raw_bytes: bytes, seeds_dir: Path | None = None
) -> dict[str, Any]:
    """Speichert eine hochgeladene MIDI-Datei unter evaluation/_seeds/ und liefert eine Kurzanalyse."""
    if not raw_bytes:
        raise ValueError("Die ausgewählte MIDI-Datei ist leer.")
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise ValueError("Die MIDI-Datei ist zu groß (maximal 5 MB).")

    orig_name = Path(filename or "seed.mid").name
    suffix = Path(orig_name).suffix.lower()
    if suffix not in (".mid", ".midi"):
        raise ValueError("Bitte eine gültige MIDI-Datei (.mid oder .midi) auswählen.")

    if seeds_dir is None:
        cfg = load_workspace_config()
        seeds_dir = cfg.evaluation_dir / "_seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    stem_slug = _safe_filename_slug(Path(orig_name).stem)
    ts_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stored_name = f"{ts_stamp}_{stem_slug}.mid"
    target_path = seeds_dir / stored_name
    target_path.write_bytes(raw_bytes)

    try:
        tok_seed = tokenize_midi_file(target_path, None, relative_path_hint=orig_name)
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise ValueError(f"Die MIDI-Datei konnte nicht gelesen werden: {exc}") from exc

    if tok_seed.total_notes <= 0 or len(tok_seed.bar_offsets) == 0:
        target_path.unlink(missing_ok=True)
        raise ValueError("Die MIDI-Datei enthält keine spielbaren Noten.")

    # Alte temporäre Seeds aufräumen (maximal 30 behalten)
    existing_seeds = sorted(seeds_dir.glob("*.mid"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_p in existing_seeds[30:]:
        old_p.unlink(missing_ok=True)

    key_tok = next((t for t in tok_seed.header_tokens if t.startswith("KEY_")), "KEY_UNKNOWN")
    tempo_tok = next((t for t in tok_seed.header_tokens if t.startswith("TEMPO_")), "TEMPO_UNKNOWN")
    tempo_bpm_val: int | None = None
    if tempo_tok != "TEMPO_UNKNOWN":
        try:
            tempo_bpm_val = int(tempo_tok.split("_")[1])
        except Exception:
            tempo_bpm_val = None
    elif tok_seed.bpm:
        tempo_bpm_val = int(round(tok_seed.bpm))

    voices = [
        VOICE_LABELS_DE.get(t.replace("HAS_", "VOICE_", 1), t)
        for t in tok_seed.header_tokens
        if t.startswith("HAS_")
    ]

    return {
        "filename": orig_name,
        "path": str(target_path),
        "total_bars": len(tok_seed.bar_offsets),
        "total_notes": int(tok_seed.total_notes),
        "key_token": key_tok,
        "key_label": _format_key_label(key_tok),
        "tempo_bpm": tempo_bpm_val,
        "voices": voices,
    }


def list_seed_songs(raw_dir: Path | None = None, limit: int = 200) -> list[dict[str, str]]:
    """Listet verfügbare Rohdaten-MIDIs als optionale Start-Seeds für das Fortsetzen auf."""
    cfg = load_workspace_config()
    root = raw_dir or Path(cfg.raw_dataset_dir)
    if not root.exists() or not root.is_dir():
        return []
    songs: list[dict[str, str]] = []
    for p in sorted(root.rglob("*.mid")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(part.startswith("_") for part in p.relative_to(root).parts[:-1]):
            continue
        songs.append({"label": rel, "path": str(p)})
        if len(songs) >= limit:
            break
    return songs


def _auto_select_has_voices(
    *,
    model: MidiTransformer,
    device: torch.device,
    use_bf16: bool,
    header_prefix_tokens: list[str],
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
    observed_header_tokens: set[str] | None,
    type_token: str | None,
    genre_token: str,
    include_drums: str,
    temperature: float,
    rng_gen: torch.Generator | None,
) -> list[str]:
    """Lässt das Modell passend zu Typ & Genre eine stimmige `HAS_*`-Besetzung wählen (inkl. Drum-Steuerung)."""
    bar_id = token_to_id.get("BAR", -1)
    vocab_size = len(token_to_id)
    include_drums_norm = str(include_drums or "auto").lower()

    available_has: list[tuple[int, str, int]] = []
    for idx_h, h_tok in enumerate(CANONICAL_HAS_VOICES):
        h_id = token_to_id.get(h_tok)
        if h_id is None:
            continue
        if observed_header_tokens is not None and h_tok not in observed_header_tokens:
            continue
        if include_drums_norm == "no" and h_tok == "HAS_DRUMS_PERC":
            continue
        available_has.append((idx_h, h_tok, h_id))

    if not available_has:
        return []

    is_multi_type = type_token in ("TYPE_SYMPHONY", "TYPE_KIT_ARRANGEMENT", "TYPE_OWN_SONG", None)
    min_auto_v = 4 if type_token == "TYPE_SYMPHONY" else (3 if is_multi_type else 1)
    max_auto_v = 6 if type_token == "TYPE_KIT_ARRANGEMENT" else (7 if is_multi_type else 2)
    min_auto_v = min(min_auto_v, len(available_has))
    max_auto_v = min(max_auto_v, len(available_has))

    cur_header_ids = [token_to_id[t] for t in header_prefix_tokens if t in token_to_id]
    picked_indices: list[int] = []
    picked_has_toks: list[str] = []

    drums_has_id = token_to_id.get("HAS_DRUMS_PERC")
    fx_has_id = token_to_id.get("HAS_FX_OTHER")
    want_drums_force = (
        include_drums_norm == "yes"
        and drums_has_id is not None
        and any(h_tok == "HAS_DRUMS_PERC" for _, h_tok, _ in available_has)
    )
    want_drums_boost = (
        include_drums_norm == "auto"
        and type_token == "TYPE_KIT_ARRANGEMENT"
        and genre_token in _GROOVE_DRUM_GENRES
        and drums_has_id is not None
    )

    with torch.no_grad():
        for _h_step in range(max_auto_v + 1):
            inp = torch.tensor([cur_header_ids], dtype=torch.long, device=device)
            logits, _ = model.forward_cached(inp, kv_caches=None)
            h_logits_cpu = logits[0, -1, :].float().cpu()

            last_idx = picked_indices[-1] if picked_indices else -1
            need_after = max(0, min_auto_v - len(picked_indices) - 1)
            cand_ids: list[int] = []
            for pos_a, (idx_h, h_tok, h_id) in enumerate(available_has):
                if idx_h <= last_idx:
                    continue
                remaining_after = len(available_has) - 1 - pos_a
                if remaining_after < need_after:
                    continue
                if h_tok == "HAS_FX_OTHER" and len(picked_indices) == 0 and len(available_has) > 1:
                    continue
                cand_ids.append(h_id)

            allow_stop = len(picked_indices) >= min_auto_v or not cand_ids
            allowed_step_ids = list(cand_ids)
            if allow_stop and bar_id >= 0:
                allowed_step_ids.append(bar_id)
            if not allowed_step_ids:
                break

            allowed_set_h = set(allowed_step_ids)
            forbid_h = [tid for tid in range(vocab_size) if tid not in allowed_set_h]
            biases_h: dict[int, float] = {}
            if want_drums_boost and drums_has_id in allowed_set_h:
                biases_h[drums_has_id] = 1.8
            if fx_has_id is not None and fx_has_id in allowed_set_h:
                biases_h[fx_has_id] = -1.6

            chosen_id = _sample_next_token_fast(
                h_logits_cpu,
                temperature=max(0.75, min(1.05, float(temperature))),
                top_k=min(12, len(allowed_step_ids)),
                top_p=0.95,
                extra_forbidden_ids=forbid_h,
                logit_biases=biases_h if biases_h else None,
                rng_gen=rng_gen,
            )
            if chosen_id == bar_id:
                break
            chosen_tok = id_to_token.get(chosen_id, "")
            if chosen_tok.startswith("HAS_") and chosen_tok not in picked_has_toks:
                picked_has_toks.append(chosen_tok)
                picked_indices.append(CANONICAL_HAS_VOICES.index(chosen_tok))
                cur_header_ids.append(chosen_id)
                if len(picked_has_toks) >= max_auto_v:
                    break
            else:
                break

    if want_drums_force and "HAS_DRUMS_PERC" not in picked_has_toks:
        if len(picked_has_toks) >= max_auto_v and max_auto_v > 1:
            # Letzte nicht-Bass-Stimme oder FX durch Drums ersetzen, damit das Limit sauber bleibt
            if "HAS_FX_OTHER" in picked_has_toks:
                picked_has_toks.remove("HAS_FX_OTHER")
            else:
                picked_has_toks.pop()
        picked_has_toks.append("HAS_DRUMS_PERC")

    # Kanonische Trainings-Reihenfolge sicherstellen
    picked_set = set(picked_has_toks)
    return [h for h in CANONICAL_HAS_VOICES if h in picked_set]


def _score_candidate(
    *,
    tokens_str: list[str],
    expected_voices: list[str],
    target_total_bars: int,
    seed_bars_count: int,
    effective_key_token: str,
    play_mode: str,
) -> dict[str, Any]:
    """Bewertet einen generierten Token-Kandidaten musikalisch (0–100 Punkte) in < 5 ms."""
    bar_idx = -1
    cur_pos = 0
    cur_voice = "VOICE_KEYS_PIANO"

    gen_voice_counts: Counter[str] = Counter()
    bar_fingerprints: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    seed_fingerprints: set[tuple[tuple[str, int, int], ...]] = set()
    gen_pitches: list[int] = []
    gen_vels: list[int] = []
    pitches_by_voice: dict[str, list[int]] = defaultdict(list)

    i = 0
    n_tok = len(tokens_str)
    while i < n_tok:
        tok = tokens_str[i]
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
                p = int(tok.split("_", 1)[1])
            except ValueError:
                i += 1
                continue
            vel_bin = 10
            if i + 1 < n_tok and tokens_str[i + 1].startswith("VEL_"):
                try:
                    vel_bin = int(tokens_str[i + 1].split("_", 1)[1])
                except ValueError:
                    pass
                i += 1
            if i + 1 < n_tok and tokens_str[i + 1].startswith("DUR_"):
                i += 1

            v_key = "VOICE_DRUMS_PERC" if is_drum else cur_voice
            if bar_idx >= 0:
                bar_fingerprints[bar_idx].append((v_key, cur_pos, p))
            if bar_idx >= seed_bars_count:
                gen_voice_counts[v_key] += 1
                gen_vels.append(vel_bin)
                if not is_drum:
                    gen_pitches.append(p)
                    pitches_by_voice[v_key].append(p)
        i += 1

    total_bars_actual = bar_idx + 1 if bar_idx >= 0 else 0
    gen_bars_target = max(1, target_total_bars - seed_bars_count)
    gen_bars_actual = max(0, total_bars_actual - seed_bars_count)

    # 1. Taktzahl-Erfüllung (0–25 Punkte)
    non_empty_gen_bars = 0
    gen_sigs: list[tuple[tuple[str, int, int], ...]] = []
    for b in range(seed_bars_count):
        sig = tuple(sorted(bar_fingerprints.get(b, [])))
        if sig:
            seed_fingerprints.add(sig)
    for b in range(seed_bars_count, total_bars_actual):
        sig = tuple(sorted(bar_fingerprints.get(b, [])))
        gen_sigs.append(sig)
        if sig:
            non_empty_gen_bars += 1

    bar_ratio = min(1.0, non_empty_gen_bars / float(gen_bars_target))
    score_bars = 25.0 * bar_ratio

    # 2. Spuren-Abdeckung (0–30 Punkte)
    exp_set = list(dict.fromkeys(expected_voices))
    if exp_set:
        min_notes_for_active = max(2, min(4, gen_bars_target // 2))
        active_expected = sum(1 for v in exp_set if gen_voice_counts.get(v, 0) >= min_notes_for_active)
        any_note_expected = sum(1 for v in exp_set if gen_voice_counts.get(v, 0) >= 1)
        voice_cov_ratio = (0.75 * (active_expected / len(exp_set))) + (0.25 * (any_note_expected / len(exp_set)))
        score_voices = 30.0 * voice_cov_ratio
    else:
        active_expected = len(gen_voice_counts)
        score_voices = 30.0 if gen_voice_counts else 0.0

    # 3. Tonarttreue (0–20 Punkte)
    harm_pcs = _harmonic_minor_pitch_classes(effective_key_token)
    if gen_pitches and harm_pcs is not None:
        in_key_ratio = sum(1 for p in gen_pitches if (p % 12) in harm_pcs) / float(len(gen_pitches))
        score_key = 20.0 * max(0.0, (in_key_ratio - 0.55) / 0.45)
        key_fit_pct = round(100.0 * in_key_ratio, 1)
    else:
        score_key = 18.0 if gen_pitches or gen_voice_counts else 0.0
        key_fit_pct = None

    # 4. Abwechslung statt Endlos-Schleife & Stottern (0–15 Punkte)
    non_empty_sigs = [s for s in gen_sigs if s]
    unique_gen_bars = len(set(non_empty_sigs))
    adj_same = sum(1 for idx in range(1, len(gen_sigs)) if gen_sigs[idx] and gen_sigs[idx] == gen_sigs[idx - 1])
    copied_seed = sum(1 for s in non_empty_sigs if s in seed_fingerprints) if seed_bars_count > 0 else 0

    if non_empty_gen_bars <= 1:
        score_variety = 3.0
    else:
        # Ziel: mindestens ~35–50 % verschiedene Takte (z. B. 4 aus 8 oder 6 aus 12 = musikalische Form)
        desired_uniq = min(non_empty_gen_bars, max(2, math.ceil(non_empty_gen_bars * 0.45)))
        uniq_part = min(1.0, unique_gen_bars / float(desired_uniq))
        adj_penalty = min(1.0, adj_same / max(1.0, non_empty_gen_bars * 0.5))
        seed_copy_penalty = min(0.7, copied_seed / max(1.0, non_empty_gen_bars * 0.7))
        score_variety = max(0.0, 15.0 * (0.65 * uniq_part + 0.35 * (1.0 - adj_penalty) - 0.35 * seed_copy_penalty))

    # Stotter-Strafe (mehr als 6 identische Töne direkt hintereinander in derselben Stimme)
    max_consec = 1
    for plist in pitches_by_voice.values():
        run_len = 1
        for k in range(1, len(plist)):
            if plist[k] == plist[k - 1]:
                run_len += 1
                if run_len > max_consec:
                    max_consec = run_len
            else:
                run_len = 1
    if max_consec >= 7:
        score_variety = max(0.0, score_variety - min(6.0, (max_consec - 6) * 1.2))

    # 5. Dynamik & Dichte (0–10 Punkte)
    unique_vels = len(set(gen_vels))
    vel_std = float(np.std(gen_vels)) if len(gen_vels) > 1 else 0.0
    dyn_score = min(6.0, (unique_vels - 1) * 1.8) if unique_vels >= 2 else 0.5
    if vel_std >= 0.8:
        dyn_score = min(6.0, dyn_score + 1.0)

    total_gen_notes = sum(gen_voice_counts.values())
    notes_per_bar = total_gen_notes / max(1.0, float(non_empty_gen_bars))
    min_ok_npb = 2.5 if play_mode in ("mono", "chords") else 4.0
    if total_gen_notes == 0:
        dens_score = 0.0
    elif notes_per_bar < min_ok_npb:
        dens_score = 4.0 * (notes_per_bar / min_ok_npb)
    else:
        dens_score = 4.0
    score_dyn = dyn_score + dens_score

    total_score = round(min(100.0, max(0.0, score_bars + score_voices + score_key + score_variety + score_dyn)), 1)
    return {
        "score": total_score,
        "bars_achieved": non_empty_gen_bars,
        "bars_target": gen_bars_target,
        "active_voices": active_expected if exp_set else len(gen_voice_counts),
        "expected_voices": len(exp_set) if exp_set else len(gen_voice_counts),
        "key_fit_pct": key_fit_pct,
        "unique_gen_bars": unique_gen_bars,
        "adjacent_same_bars": adj_same,
        "unique_velocities": unique_vels,
        "max_consec_same_pitch": max_consec,
    }


def _run_single_candidate(
    *,
    model: MidiTransformer,
    device: torch.device,
    use_bf16: bool,
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
    observed_header_tokens: set[str] | None,
    header_tokens_base: list[str],
    prefix_body: list[str],
    auto_ensemble_mode: bool,
    auto_header_prefix: list[str],
    seed_has_tokens: list[str],
    type_token: str | None,
    genre_token: str,
    include_drums: str,
    effective_voices: list[str],
    used_seed_song: str | None,
    seed_bars_count: int,
    seed_mode: str,
    normalized_play_mode: str,
    clamped_min_p: int,
    clamped_max_p: int,
    effective_key_for_scale: str,
    eff_timesig_tok: str,
    scale_lock: bool,
    clamped_bars: int,
    temperature: float,
    top_p: float,
    top_k: int,
    rep_pen: float,
    rng_gen: torch.Generator | None,
) -> dict[str, Any]:
    """Führt einen einzelnen, vollständig vektorisierten Generierungs-Durchlauf aus."""
    vocab_size = len(token_to_id)
    ctx_len = model.cfg.context_len
    pad_id = token_to_id.get("PAD", 0)
    bos_id = token_to_id.get("BOS", 1)
    eos_id = token_to_id.get("EOS", 2)
    unk_id = token_to_id.get("UNK", 3)
    bar_id = token_to_id.get("BAR", -1)

    header_tokens = list(header_tokens_base)
    auto_selected_voices: list[str] = []

    if auto_ensemble_mode:
        picked_has = _auto_select_has_voices(
            model=model,
            device=device,
            use_bf16=use_bf16,
            header_prefix_tokens=auto_header_prefix,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            observed_header_tokens=observed_header_tokens,
            type_token=type_token,
            genre_token=genre_token,
            include_drums=include_drums,
            temperature=temperature,
            rng_gen=rng_gen,
        )
        # Bei Seed-Ausbau die Original-Seed-Stimmen sauber mit den Auto-Kit-Stimmen vereinigen!
        merged_has_set = set(picked_has) | set(seed_has_tokens)
        merged_has = [h for h in CANONICAL_HAS_VOICES if h in merged_has_set and h in token_to_id]
        header_tokens = [t for t in header_tokens if not t.startswith("HAS_")] + merged_has
        auto_selected_voices = [h.replace("HAS_", "VOICE_", 1) for h in merged_has]

    header_ids = [token_to_id[t] for t in header_tokens if t in token_to_id]
    generated_ids = list(header_ids) + [token_to_id[t] for t in prefix_body if t in token_to_id]

    # Token-Index-Tabellen
    pitch_ids: list[int] = []
    pitch_id_to_midi: dict[int, int] = {}
    drum_ids: list[int] = []
    pos_id_to_step: dict[int, int] = {}
    voice_id_to_name: dict[int, str] = {}
    voice_name_to_id: dict[str, int] = {}
    vel_id_to_bin: dict[int, int] = {}
    vel_bin_to_id: dict[int, int] = {}
    dur_id_to_steps: dict[int, int] = {}

    for tok, tid in token_to_id.items():
        if tok.startswith("PITCH_"):
            try:
                pitch_ids.append(tid)
                pitch_id_to_midi[tid] = int(tok.split("_")[1])
            except Exception:
                pass
        elif tok.startswith("DRUM_"):
            drum_ids.append(tid)
        elif tok.startswith("POS_"):
            try:
                pos_id_to_step[tid] = int(tok.split("_")[1])
            except Exception:
                pass
        elif tok.startswith("VOICE_"):
            voice_id_to_name[tid] = tok
            voice_name_to_id[tok] = tid
        elif tok.startswith("VEL_"):
            try:
                vb = int(tok.split("_")[1])
                vel_id_to_bin[tid] = vb
                vel_bin_to_id[vb] = tid
            except Exception:
                pass
        elif tok.startswith("DUR_"):
            try:
                dur_id_to_steps[tid] = int(tok.split("_")[1])
            except Exception:
                pass

    pos_id_set = set(pos_id_to_step.keys())
    pitch_id_set = set(pitch_ids)
    drum_id_set = set(drum_ids)
    voice_id_set = set(voice_id_to_name.keys())
    vel_id_set = set(vel_id_to_bin.keys())
    dur_id_set = set(dur_id_to_steps.keys())

    # Ziel-Stimmen-Menge bestimmen
    if effective_voices:
        target_voices = list(dict.fromkeys(effective_voices))
    elif auto_selected_voices:
        target_voices = list(dict.fromkeys(auto_selected_voices))
    else:
        target_voices = [
            t.replace("HAS_", "VOICE_", 1)
            for t in header_tokens
            if t.startswith("HAS_") and t.replace("HAS_", "VOICE_", 1) in voice_name_to_id
        ]

    active_voice_focus = target_voices[0] if len(target_voices) == 1 else None
    is_mono_mode = normalized_play_mode == "mono" and len(target_voices) == 1
    is_melodic_mode = normalized_play_mode == "melodic"
    is_chords_mode = normalized_play_mode == "chords"

    # Statische Verbots-Maske EINMALIG als Bool-Tensor bauen (spart hunderte Listen-Kopien!)
    base_forbidden_mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in (pad_id, bos_id, unk_id):
        if 0 <= tid < vocab_size:
            base_forbidden_mask[tid] = True
    for tok, tid in token_to_id.items():
        if tok.startswith(("TYPE_", "TIER_", "GENRE_", "MOOD_", "KEY_", "TEMPO_", "TIMESIG_", "HAS_")):
            base_forbidden_mask[tid] = True

    if target_voices:
        allowed_v_set = set(target_voices)
        for v_tok, v_tid in voice_name_to_id.items():
            if v_tok not in allowed_v_set:
                base_forbidden_mask[v_tid] = True
        if allowed_v_set == {"VOICE_DRUMS_PERC"}:
            for pid in pitch_ids:
                base_forbidden_mask[pid] = True
        elif "VOICE_DRUMS_PERC" not in allowed_v_set:
            for did in drum_ids:
                base_forbidden_mask[did] = True

        # Bei genau 1 Instrument ohne Seed direkt mit POS_0 + gewählter Stimme starten
        if len(target_voices) == 1 and not used_seed_song:
            pos0_id = token_to_id.get("POS_0")
            v_id = voice_name_to_id.get(target_voices[0])
            if pos0_id is not None and v_id is not None:
                generated_ids.extend([pos0_id, v_id])

    # Tonumfang- & Scale-Lock-Leitplanke in die statische Basis-Maske einbrennen
    scale_pcs = _scale_pitch_classes_for_key(effective_key_for_scale) if scale_lock else None
    for p in range(128):
        pid = token_to_id.get(f"PITCH_{p}")
        if pid is None:
            continue
        if p < clamped_min_p or p > clamped_max_p:
            base_forbidden_mask[pid] = True
        elif scale_pcs is not None and (p % 12) not in scale_pcs:
            base_forbidden_mask[pid] = True

    bar_max_pos, strong_chord_pos_set, min_melodic_pos = _bar_grid_for_timesig(eff_timesig_tok)
    non_chord_pos_ids = [tid for tid, sv in pos_id_to_step.items() if sv not in strong_chord_pos_set]
    long_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val >= 48]
    med_long_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val >= 24]
    short_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val <= 6]
    tiny_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val <= 5]
    singable_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if 6 <= d_val <= 36]
    sustained_melody_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if 12 <= d_val <= 36]
    mono_micro_pos_ids = [tid for tid, sv in pos_id_to_step.items() if sv % 3 != 0]

    seed_bars_in_prefix = seed_bars_count if used_seed_song else 0
    bars_seen = sum(1 for tid in generated_ids if tid == bar_id)
    target_total_bars = (seed_bars_in_prefix + clamped_bars) if used_seed_song else clamped_bars

    # Dynamisches Token-Budget (großzügig für volle 16–32 Takte bei 6-Spur-Kits!)
    est_voice_count = max(1, len(target_voices))
    if est_voice_count <= 1:
        tokens_per_bar_budget = 220
    elif est_voice_count <= 3:
        tokens_per_bar_budget = 440
    else:
        tokens_per_bar_budget = 780
    max_new_tokens = min(18000, max(640, clamped_bars * tokens_per_bar_budget))

    # Vorbereitetes Tracking für Seed-Takt-Fingerprints (damit monotone 1-Takt-Seeds nicht starr geloopt werden)
    seed_bar_maps: list[dict[tuple[int, str], set[int]]] = []
    if used_seed_song:
        cur_sm: dict[tuple[int, str], set[int]] = defaultdict(set)
        s_pos = 0
        s_voice = active_voice_focus or "VOICE_KEYS_PIANO"
        seen_first_b = False
        for tid in generated_ids[len(header_ids):]:
            if tid == bar_id:
                if seen_first_b and cur_sm:
                    seed_bar_maps.append({k: set(v) for k, v in cur_sm.items()})
                    cur_sm = defaultdict(set)
                seen_first_b = True
                s_pos = 0
            elif tid in pos_id_to_step:
                s_pos = pos_id_to_step[tid]
            elif tid in voice_id_to_name:
                s_voice = voice_id_to_name[tid]
            elif tid in pitch_id_set:
                cur_sm[(s_pos, s_voice)].add(tid)
        if seen_first_b and cur_sm:
            seed_bar_maps.append({k: set(v) for k, v in cur_sm.items()})

    step_inp = torch.empty((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        kv_caches = None
        cache_len = 0
        mono_note_done_at_pos = False
        recent_pitch_ids: list[int] = []
        recent_midi_pitches: list[int] = []
        recent_dur_ids: list[int] = []

        # Takt- & Stimmen-Tracking (für aktive Spuren-Abdeckung, Anti-Loop & Dynamik!)
        cur_bar_positions: list[int] = []
        cur_pos_step: int | None = None
        cur_voice_name: str | None = active_voice_focus
        notes_at_cur_pos = 0
        pitches_at_cur_pos: set[int] = set()
        cur_bar_note_count = 0

        cur_bar_pos_pitch_map: dict[int, int] = {}
        prev_bar_pos_pitch_map: dict[int, int] = {}
        prev2_bar_pos_pitch_map: dict[int, int] = {}

        cur_bar_full_map: dict[tuple[int, str], set[int]] = defaultdict(set)
        prev_bar_full_map: dict[tuple[int, str], set[int]] = seed_bar_maps[-1] if seed_bar_maps else {}
        prev2_bar_full_map: dict[tuple[int, str], set[int]] = seed_bar_maps[-2] if len(seed_bar_maps) >= 2 else {}

        # Zählt generierte Noten pro Stimme (nur im NEU generierten Bereich!)
        gen_voice_note_counts: Counter[str] = Counter()
        cur_bar_voice_counts: Counter[str] = Counter()
        voice_last_active_bar: dict[str, int] = {}
        recent_vel_bins_by_voice: dict[str, list[int]] = defaultdict(list)

        if not used_seed_song and len(target_voices) == 1:
            if len(generated_ids) >= 2 and generated_ids[-2] in pos_id_to_step:
                cur_pos_step = pos_id_to_step[generated_ids[-2]]
                cur_bar_positions = [cur_pos_step]
            if generated_ids and generated_ids[-1] in voice_id_to_name:
                cur_voice_name = voice_id_to_name[generated_ids[-1]]

        is_multi_voice = len(target_voices) >= 2

        for _step_idx in range(max_new_tokens):
            if kv_caches is None or cache_len >= ctx_len:
                if len(generated_ids) <= ctx_len:
                    window = generated_ids
                else:
                    tail_budget = max(32, int(ctx_len * 0.75) - len(header_ids))
                    window = header_ids + generated_ids[-tail_budget:]
                inp = torch.tensor([window], dtype=torch.long, device=device)
                logits, kv_caches = model.forward_cached(inp, kv_caches=None)
                cache_len = len(window)
            else:
                step_inp[0, 0] = generated_ids[-1]
                logits, kv_caches = model.forward_cached(step_inp, kv_caches=kv_caches)
                cache_len += 1

            # Einmaliger 2-KB-Transfer auf CPU -> gesamtes Regelwerk läuft blitzschnell ohne CUDA-Overhead!
            next_logits_cpu = logits[0, -1, :].float().cpu()
            last_tid = generated_ids[-1] if generated_ids else -1
            step_forbidden: list[int] = []
            step_biases: dict[int, float] = {}

            # Volle Taktzahl garantieren: EOS erst erlauben, wenn target_total_bars erreicht UND letzter Takt nicht leer!
            if bars_seen < target_total_bars or cur_bar_note_count == 0:
                step_forbidden.append(eos_id)

            expecting_vel = last_tid in pitch_id_set or last_tid in drum_id_set
            expecting_dur = last_tid in vel_id_set
            in_note_boundary = last_tid in dur_id_set
            cur_is_drum_voice = cur_voice_name == "VOICE_DRUMS_PERC"
            gen_bars_elapsed = max(0, bars_seen - seed_bars_in_prefix)

            if not expecting_vel and not expecting_dur:
                # Saubere Trennung Melodie <-> Drums je nach aktiver Stimme!
                if cur_voice_name is not None:
                    if cur_is_drum_voice:
                        step_forbidden.extend(pitch_ids)
                    else:
                        step_forbidden.extend(drum_ids)

                # Keine leeren Takte zulassen (nach BAR/POS/VOICE kein sofortiges BAR/EOS)
                if last_tid == bar_id or last_tid in pos_id_set or last_tid in voice_id_set:
                    if cur_bar_note_count == 0 or is_melodic_mode or is_chords_mode or is_mono_mode:
                        step_forbidden.append(bar_id)
                        step_forbidden.append(eos_id)

                # Aktive Spuren-Steuerung im Mehrspur-Modus (verhindert stumme Geister-Spuren!)
                if is_multi_voice and (last_tid in pos_id_set or in_note_boundary):
                    for v_tok in target_voices:
                        v_tid = voice_name_to_id.get(v_tok)
                        if v_tid is None:
                            continue
                        n_so_far = gen_voice_note_counts.get(v_tok, 0)
                        if n_so_far == 0:
                            # Noch komplett stumme Wunsch-Stimme sanft aber bestimmt ins Arrangement holen!
                            if gen_bars_elapsed >= 3:
                                boost = 4.2
                            elif gen_bars_elapsed >= 2:
                                boost = 2.6
                            elif gen_bars_elapsed >= 1:
                                boost = 1.4
                            else:
                                boost = 0.8
                            if v_tok == "VOICE_DRUMS_PERC":
                                boost += 0.6
                            step_biases[v_tid] = step_biases.get(v_tid, 0.0) + boost
                        elif bars_seen - voice_last_active_bar.get(v_tok, bars_seen) >= 2:
                            # Stimme war 2+ Takte still -> freundlich wieder einladen
                            step_biases[v_tid] = step_biases.get(v_tid, 0.0) + 1.1
                        elif (
                            cur_bar_voice_counts.get(v_tok, 0) == 0
                            and cur_voice_name is not None
                            and cur_bar_voice_counts.get(cur_voice_name, 0) >= 6
                        ):
                            step_biases[v_tid] = step_biases.get(v_tid, 0.0) + 0.65

                    # Wenn im 2./3. generierten Takt noch gewünschte Stimmen komplett stumm sind,
                    # nicht sofort den Takt beenden, falls noch Luft im Takt ist
                    if (
                        in_note_boundary
                        and gen_bars_elapsed >= 2
                        and cur_bar_note_count < 48
                        and any(gen_voice_note_counts.get(v, 0) == 0 for v in target_voices)
                    ):
                        step_biases[bar_id] = step_biases.get(bar_id, 0.0) - 1.5

                # Allgemeiner sanfter Anti-1-Takt-Endlosschleifen-Schutz (für ALLE Modi & monotone Seeds!)
                if (
                    (last_tid in pos_id_set or last_tid in voice_id_set)
                    and cur_pos_step is not None
                    and cur_voice_name is not None
                    and not cur_is_drum_voice
                    and prev_bar_full_map
                    and prev_bar_full_map == prev2_bar_full_map
                ):
                    rep_set = prev_bar_full_map.get((cur_pos_step, cur_voice_name))
                    if rep_set:
                        for rep_pid in rep_set:
                            step_biases[rep_pid] = step_biases.get(rep_pid, 0.0) - 1.9

                # Modus „Solo-Melodie (Mono)“
                if is_mono_mode:
                    if mono_note_done_at_pos:
                        step_forbidden.extend(pitch_ids)
                    step_forbidden.extend(mono_micro_pos_ids)

                    if in_note_boundary:
                        last_p = cur_bar_positions[-1] if cur_bar_positions else -1
                        min_next_p = (last_p + 6) if last_p >= 0 else 0
                        for tid_p, sv in pos_id_to_step.items():
                            if sv < min_next_p or sv >= bar_max_pos:
                                step_forbidden.append(tid_p)
                        has_future_pos = any(
                            min_next_p <= sv < bar_max_pos and sv % 3 == 0
                            for sv in pos_id_to_step.values()
                        )
                        if len(cur_bar_positions) < min(2, min_melodic_pos) and has_future_pos:
                            step_forbidden.append(bar_id)
                            step_forbidden.append(eos_id)
                        elif len(cur_bar_positions) >= 6:
                            step_biases[bar_id] = step_biases.get(bar_id, 0.0) + 1.4

                    if last_tid in pos_id_set or last_tid in voice_id_set:
                        if len(recent_midi_pitches) >= 4:
                            p_hist = recent_midi_pitches[-4:]
                            d1, d2, d3 = p_hist[1] - p_hist[0], p_hist[2] - p_hist[1], p_hist[3] - p_hist[2]
                            cur_m = p_hist[3]
                            if d1 > 0 and d2 > 0 and d3 > 0:
                                for pid, m_val in pitch_id_to_midi.items():
                                    if m_val > cur_m:
                                        step_biases[pid] = step_biases.get(pid, 0.0) - 3.5
                            elif d1 < 0 and d2 < 0 and d3 < 0:
                                for pid, m_val in pitch_id_to_midi.items():
                                    if m_val < cur_m:
                                        step_biases[pid] = step_biases.get(pid, 0.0) - 3.5
                            if p_hist[3] == p_hist[1] and p_hist[2] == p_hist[0] and p_hist[3] != p_hist[2]:
                                pp_tid = token_to_id.get(f"PITCH_{p_hist[2]}")
                                if pp_tid is not None:
                                    step_biases[pp_tid] = step_biases.get(pp_tid, 0.0) - 3.0

                        if (
                            cur_pos_step is not None
                            and prev_bar_pos_pitch_map
                            and prev_bar_pos_pitch_map == prev2_bar_pos_pitch_map
                            and cur_pos_step in prev_bar_pos_pitch_map
                        ):
                            rep_pid = prev_bar_pos_pitch_map[cur_pos_step]
                            step_biases[rep_pid] = step_biases.get(rep_pid, 0.0) - 1.5

                # Modus „Akkorde + Melodie“
                elif is_melodic_mode and not cur_is_drum_voice:
                    if pitches_at_cur_pos:
                        step_forbidden.extend(pitches_at_cur_pos)
                    if in_note_boundary:
                        last_p = cur_bar_positions[-1] if cur_bar_positions else -1
                        pos_note_cap = 5 if (cur_pos_step == 0) else 4
                        if notes_at_cur_pos >= pos_note_cap:
                            step_forbidden.extend(pitch_ids)
                            if len(target_voices) == 1:
                                step_forbidden.extend(voice_id_set)

                        has_future_pos = any(last_p < sv < bar_max_pos for sv in pos_id_to_step.values())
                        if len(cur_bar_positions) < min_melodic_pos and has_future_pos:
                            step_forbidden.append(bar_id)
                            step_forbidden.append(eos_id)
                            for tid_p, sv in pos_id_to_step.items():
                                if sv <= last_p or sv >= bar_max_pos:
                                    step_forbidden.append(tid_p)

                # Modus „Akkorde / Pads“
                elif is_chords_mode and not cur_is_drum_voice:
                    if pitches_at_cur_pos:
                        step_forbidden.extend(pitches_at_cur_pos)
                    step_forbidden.extend(non_chord_pos_ids)
                    if in_note_boundary and notes_at_cur_pos < 3 and cur_voice_name != "VOICE_BASS":
                        step_forbidden.append(bar_id)
                        step_forbidden.append(eos_id)
                        step_forbidden.extend(pos_id_set)
                        if len(target_voices) == 1:
                            step_forbidden.extend(voice_id_set)
                        for pid in pitch_ids:
                            step_biases[pid] = step_biases.get(pid, 0.0) + 1.5

            elif expecting_vel and not cur_is_drum_voice:
                # Sanfter Anti-Dynamik-Einfrier-Schutz: nach 8 identischen Velocities sanfte Nachbar-Stufen einladen
                v_key = cur_voice_name or "DEFAULT"
                vh = recent_vel_bins_by_voice.get(v_key)
                if vh and len(vh) >= 8 and len(set(vh[-8:])) == 1:
                    stuck_bin = vh[-1]
                    stuck_tid = vel_bin_to_id.get(stuck_bin)
                    if stuck_tid is not None:
                        step_biases[stuck_tid] = step_biases.get(stuck_tid, 0.0) - 1.2
                    for nb in (stuck_bin - 1, stuck_bin + 1):
                        nb_tid = vel_bin_to_id.get(nb)
                        if nb_tid is not None:
                            step_biases[nb_tid] = step_biases.get(nb_tid, 0.0) + 0.55

            elif expecting_dur and not cur_is_drum_voice:
                if is_mono_mode:
                    for did in tiny_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) - 5.0
                    for did in singable_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) + 1.2
                    if len(recent_dur_ids) >= 2 and all(dur_id_to_steps.get(d, 12) <= 6 for d in recent_dur_ids[-2:]):
                        for did in sustained_melody_dur_ids:
                            step_biases[did] = step_biases.get(did, 0.0) + 1.4
                    if len(recent_dur_ids) >= 3 and len(set(recent_dur_ids[-3:])) == 1:
                        same_d = recent_dur_ids[-1]
                        step_biases[same_d] = step_biases.get(same_d, 0.0) - 2.0
                elif is_melodic_mode:
                    if cur_pos_step != 0 or notes_at_cur_pos >= 2:
                        for did in long_dur_ids:
                            step_biases[did] = step_biases.get(did, 0.0) - 2.8
                elif is_chords_mode:
                    for did in med_long_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) + 1.6
                    for did in short_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) - 2.8

            next_id = _sample_next_token_fast(
                next_logits_cpu,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                base_forbidden_mask=base_forbidden_mask,
                extra_forbidden_ids=step_forbidden if step_forbidden else None,
                repetition_penalty=rep_pen if not expecting_vel and not expecting_dur else 1.0,
                penalize_ids=recent_pitch_ids[-12:] if (rep_pen > 1.0 and not expecting_vel and not expecting_dur) else None,
                logit_biases=step_biases if step_biases else None,
                rng_gen=rng_gen,
            )

            if next_id == eos_id:
                generated_ids.append(next_id)
                break

            if next_id == bar_id:
                if bars_seen >= target_total_bars:
                    generated_ids.append(eos_id)
                    break
                bars_seen += 1
                mono_note_done_at_pos = False
                prev2_bar_pos_pitch_map = prev_bar_pos_pitch_map
                prev_bar_pos_pitch_map = cur_bar_pos_pitch_map
                cur_bar_pos_pitch_map = {}

                prev2_bar_full_map = prev_bar_full_map
                prev_bar_full_map = {k: set(v) for k, v in cur_bar_full_map.items()}
                cur_bar_full_map = defaultdict(set)

                cur_bar_positions = []
                cur_pos_step = None
                notes_at_cur_pos = 0
                pitches_at_cur_pos.clear()
                cur_bar_note_count = 0
                cur_bar_voice_counts.clear()
                if not active_voice_focus:
                    cur_voice_name = None
            elif next_id in pos_id_to_step:
                mono_note_done_at_pos = False
                cur_pos_step = pos_id_to_step[next_id]
                if not cur_bar_positions or cur_bar_positions[-1] != cur_pos_step:
                    cur_bar_positions.append(cur_pos_step)
                notes_at_cur_pos = 0
                pitches_at_cur_pos.clear()
            elif next_id in voice_id_to_name:
                cur_voice_name = voice_id_to_name[next_id]
                notes_at_cur_pos = 0
                pitches_at_cur_pos.clear()
            elif next_id in pitch_id_set or next_id in drum_id_set:
                is_drum_tok = next_id in drum_id_set
                v_actual = "VOICE_DRUMS_PERC" if is_drum_tok else (cur_voice_name or "VOICE_KEYS_PIANO")
                gen_voice_note_counts[v_actual] += 1
                cur_bar_voice_counts[v_actual] += 1
                voice_last_active_bar[v_actual] = bars_seen
                cur_bar_note_count += 1
                if not is_drum_tok:
                    mono_note_done_at_pos = True
                    notes_at_cur_pos += 1
                    pitches_at_cur_pos.add(next_id)
                    if cur_pos_step is not None:
                        cur_bar_full_map[(cur_pos_step, v_actual)].add(next_id)
                        if cur_pos_step not in cur_bar_pos_pitch_map:
                            cur_bar_pos_pitch_map[cur_pos_step] = next_id
                    recent_pitch_ids.append(next_id)
                    if len(recent_pitch_ids) > 24:
                        recent_pitch_ids.pop(0)
                    if next_id in pitch_id_to_midi:
                        recent_midi_pitches.append(pitch_id_to_midi[next_id])
                        if len(recent_midi_pitches) > 24:
                            recent_midi_pitches.pop(0)
            elif next_id in vel_id_set:
                v_key = cur_voice_name or "DEFAULT"
                v_hist = recent_vel_bins_by_voice[v_key]
                v_hist.append(vel_id_to_bin[next_id])
                if len(v_hist) > 12:
                    v_hist.pop(0)
            elif next_id in dur_id_set:
                recent_dur_ids.append(next_id)
                if len(recent_dur_ids) > 12:
                    recent_dur_ids.pop(0)

            generated_ids.append(next_id)

    tokens_str = [id_to_token.get(tid, "UNK") for tid in generated_ids]
    quality = _score_candidate(
        tokens_str=tokens_str,
        expected_voices=target_voices,
        target_total_bars=target_total_bars,
        seed_bars_count=seed_bars_in_prefix,
        effective_key_token=effective_key_for_scale,
        play_mode=normalized_play_mode,
    )
    return {
        "generated_ids": generated_ids,
        "tokens_str": tokens_str,
        "header_tokens": header_tokens,
        "auto_selected_voices": auto_selected_voices,
        "target_voices": target_voices,
        "bars_seen": bars_seen,
        "quality": quality,
    }


def generate_midi_from_checkpoint(
    *,
    checkpoint_path: str | Path,
    type_token: str | None = None,
    tier_token: str | None = None,
    genre_token: str = "GENRE_ORCHESTRAL",
    mood_tokens: list[str] | None = None,
    key_token: str = "KEY_E_MIN",
    tempo_bpm: int = 100,
    time_signature_token: str = "TIMESIG_4_4",
    section_token: str | None = None,
    voice_focus: str | None = None,
    allowed_voices: list[str] | None = None,
    play_mode: str = "poly",  # poly | melodic | chords | mono
    include_drums: str = "auto",  # auto | yes | no
    seed_mode: str = "continue",  # continue | expand
    num_candidates: int = 1,  # 1..4 (Best-of-N Qualitäts-Auswahl)
    min_pitch: int = 24,
    max_pitch: int = 96,
    scale_lock: bool = False,
    target_bars: int = 16,
    temperature: float = 0.90,
    top_p: float = 0.92,
    top_k: int = 48,
    repetition_penalty: float = 1.08,
    seed: int | None = None,
    seed_midi_path: str | None = None,
    seed_bars: int = 4,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generiert eine neue Mehrspur-MIDI-Datei (optional Best-of-N) und speichert sie inkl. Metadaten."""
    t0 = time.time()
    ckpt_file = Path(checkpoint_path)
    loaded = _load_checkpoint_cached(ckpt_file)

    model: MidiTransformer = loaded["model"]
    device: torch.device = loaded["device"]
    use_bf16: bool = bool(loaded["use_bf16"])
    token_to_id: dict[str, int] = loaded["token_to_id"]
    id_to_token: dict[int, str] = loaded["id_to_token"]
    observed_header_tokens: set[str] | None = loaded.get("observed_header_tokens")

    # Optionaler Stimmen-Fokus vorab ermitteln
    effective_voices: list[str] = []
    if allowed_voices:
        effective_voices = [v for v in allowed_voices if v in token_to_id and v.startswith("VOICE_")]
    elif voice_focus and voice_focus in token_to_id:
        effective_voices = [voice_focus]

    skipped_untrained: list[str] = []

    def _can_emit_cond(tok: str | None) -> bool:
        if not tok or tok not in token_to_id:
            return False
        if observed_header_tokens is not None and tok not in observed_header_tokens:
            skipped_untrained.append(tok)
            return False
        return True

    norm_seed_mode = "expand" if str(seed_mode or "continue").lower() == "expand" else "continue"
    norm_include_drums = str(include_drums or "auto").lower()
    if norm_include_drums not in ("auto", "yes", "no"):
        norm_include_drums = "auto"

    # 1. Prompt / Seed-Tokens zusammenbauen
    used_seed_song: str | None = None
    header_tokens_base: list[str] = []
    auto_header_prefix: list[str] = []
    prefix_body: list[str] = []
    auto_ensemble_mode = False
    seed_has_tokens: list[str] = []
    actual_seed_bars = 0
    eff_type_token = type_token

    if seed_midi_path and Path(seed_midi_path).exists():
        sp = Path(seed_midi_path)
        txt_p = sp.with_suffix(".txt")
        meta = load_sidecar_yaml(txt_p if txt_p.exists() else None)
        tok_seed = tokenize_midi_file(sp, meta)

        raw_seed_header = [t for t in tok_seed.header_tokens if t in token_to_id]
        seed_has_tokens = [t for t in raw_seed_header if t.startswith("HAS_")]
        seed_voice_tokens = [
            h.replace("HAS_", "VOICE_", 1)
            for h in seed_has_tokens
            if h.replace("HAS_", "VOICE_", 1) in token_to_id
        ]
        seed_key_tok = next((t for t in raw_seed_header if t.startswith("KEY_")), key_token)
        seed_tempo_tok = next((t for t in raw_seed_header if t.startswith("TEMPO_")), normalize_tempo_token(tempo_bpm))
        seed_ts_tok = next((t for t in raw_seed_header if t.startswith("TIMESIG_")), time_signature_token)
        seed_genre = next((t for t in raw_seed_header if t.startswith("GENRE_")), "GENRE_OTHER")

        if norm_seed_mode == "expand":
            # Seed zum Mehrspur-Arrangement ausbauen:
            # Tonart/Tempo/Taktart + Original-Seed-Spur behalten, aber Genre/Typ/Mehrspur-Besetzung vom Nutzer nehmen!
            if eff_type_token not in ("TYPE_KIT_ARRANGEMENT", "TYPE_SYMPHONY"):
                eff_type_token = (
                    "TYPE_SYMPHONY"
                    if genre_token in ("GENRE_ORCHESTRAL", "GENRE_CLASSICAL")
                    else "TYPE_KIT_ARRANGEMENT"
                )
            eff_tier_tok = tier_token or ("TIER_LIBRARY" if eff_type_token == "TYPE_SYMPHONY" else "TIER_CURATED")
            header_tokens_base = ["BOS"]
            if _can_emit_cond(eff_type_token):
                header_tokens_base.append(eff_type_token)  # type: ignore[arg-type]
            if _can_emit_cond(eff_tier_tok):
                header_tokens_base.append(eff_tier_tok)
            if _can_emit_cond(genre_token):
                header_tokens_base.append(genre_token)
            elif _can_emit_cond(seed_genre):
                header_tokens_base.append(seed_genre)
            for m in (mood_tokens or [])[:3]:
                if _can_emit_cond(m):
                    header_tokens_base.append(m)
            if seed_key_tok in token_to_id:
                header_tokens_base.append(seed_key_tok)
            if seed_tempo_tok in token_to_id:
                header_tokens_base.append(seed_tempo_tok)
            if seed_ts_tok in token_to_id:
                header_tokens_base.append(seed_ts_tok)

            if effective_voices:
                # Original-Seed-Stimmen immer behalten, damit der Seed nicht abgeschnitten wird!
                merged_v = list(dict.fromkeys(seed_voice_tokens + effective_voices))
                ordered_v = [v for v in CANONICAL_VOICES if v in set(merged_v)]
                effective_voices = ordered_v
                for v in ordered_v:
                    ht = VOICE_TO_HAS_TOKEN.get(v)
                    if _can_emit_cond(ht):
                        header_tokens_base.append(ht)  # type: ignore[arg-type]
            else:
                auto_ensemble_mode = True
                auto_header_prefix = list(header_tokens_base)
        else:
            # Klassisches Fortsetzen: Seed-Header übernehmen, aber zusätzlich gewählte Stimmen sauber im Header ergänzen!
            seed_has_count = len(seed_has_tokens)
            for tok in raw_seed_header:
                if tok == "BOS":
                    header_tokens_base.append(tok)
                    continue
                if tok.startswith("HAS_"):
                    continue  # HAS_* unten konsistent anhängen
                if observed_header_tokens is None or tok in observed_header_tokens:
                    header_tokens_base.append(tok)
                    continue
                if tok.startswith("TYPE_"):
                    skipped_untrained.append(tok)
                    modern_genres = {"GENRE_HIP_HOP", "GENRE_TRAP", "GENRE_RNB_SOUL", "GENRE_ELECTRONIC", "GENRE_CINEMATIC", "GENRE_POP"}
                    prefer_kit = seed_has_count <= 6 and seed_genre in modern_genres
                    fallback_types = (
                        ("TYPE_KIT_ARRANGEMENT", "TYPE_SYMPHONY", "TYPE_MELODY_LOOP")
                        if prefer_kit
                        else ("TYPE_SYMPHONY", "TYPE_KIT_ARRANGEMENT", "TYPE_MELODY_LOOP")
                    )
                    for fb_t in fallback_types:
                        if fb_t in token_to_id and fb_t in observed_header_tokens:
                            header_tokens_base.append(fb_t)
                            break
                elif tok.startswith("GENRE_"):
                    skipped_untrained.append(tok)
                    for fb_g in ("GENRE_ORCHESTRAL", "GENRE_CINEMATIC", "GENRE_OTHER"):
                        if fb_g in token_to_id and fb_g in observed_header_tokens:
                            header_tokens_base.append(fb_g)
                            break
                else:
                    skipped_untrained.append(tok)

            if effective_voices:
                # Falls der Nutzer gezielt Stimmen gewählt hat, deren HAS_* sauber in den Header aufnehmen
                wanted_has = {VOICE_TO_HAS_TOKEN[v] for v in effective_voices if v in VOICE_TO_HAS_TOKEN}
                merged_has_set = set(seed_has_tokens) | wanted_has
                for h_tok in CANONICAL_HAS_VOICES:
                    if h_tok in merged_has_set and _can_emit_cond(h_tok):
                        header_tokens_base.append(h_tok)
            else:
                for h_tok in seed_has_tokens:
                    if _can_emit_cond(h_tok):
                        header_tokens_base.append(h_tok)

        n_seed = max(1, min(int(seed_bars), max(1, len(tok_seed.bar_offsets) - 1)))
        if len(tok_seed.bar_offsets) > n_seed:
            cut_idx = tok_seed.bar_offsets[n_seed]
            prefix_body = [t for t in tok_seed.all_tokens[len(tok_seed.header_tokens) : cut_idx] if t in token_to_id]
        else:
            prefix_body = [t for t in tok_seed.body_tokens[:-1] if t in token_to_id]
        actual_seed_bars = sum(1 for t in prefix_body if t == "BAR")
        # Neuen Takt direkt nach dem Seed eröffnen, damit alle (auch neue!) Stimmen sauber auf Schlag 1 starten
        if not prefix_body or prefix_body[-1] != "BAR":
            prefix_body.append("BAR")
        used_seed_song = sp.name
    else:
        # Freie Generierung ohne Seed: Typ & Besetzung automatisch konsistent halten!
        if not effective_voices and eff_type_token in ("TYPE_MELODY_LOOP", "TYPE_RHYTHM_LOOP", "TYPE_INSTRUMENT_PHRASE"):
            # Wenn Auto-Kit / Alle gewählt ist, aber noch ein 1-Spur-Typ stand -> sauber auf Mehrspur heben!
            eff_type_token = (
                "TYPE_SYMPHONY"
                if genre_token in ("GENRE_ORCHESTRAL", "GENRE_CLASSICAL")
                else "TYPE_KIT_ARRANGEMENT"
            )
        header_tokens_base = ["BOS"]
        if _can_emit_cond(eff_type_token):
            header_tokens_base.append(eff_type_token)  # type: ignore[arg-type]
        if _can_emit_cond(tier_token):
            header_tokens_base.append(tier_token)  # type: ignore[arg-type]
        if _can_emit_cond(genre_token):
            header_tokens_base.append(genre_token)
        elif genre_token in token_to_id and observed_header_tokens is not None:
            for fb_g in ("GENRE_ORCHESTRAL", "GENRE_CINEMATIC", "GENRE_OTHER"):
                if fb_g in token_to_id and fb_g in observed_header_tokens:
                    header_tokens_base.append(fb_g)
                    break
        for m in (mood_tokens or [])[:3]:
            if _can_emit_cond(m):
                header_tokens_base.append(m)
        if key_token in token_to_id:
            header_tokens_base.append(key_token)
        tempo_tok = normalize_tempo_token(tempo_bpm)
        if tempo_tok in token_to_id:
            header_tokens_base.append(tempo_tok)
        if time_signature_token in token_to_id:
            header_tokens_base.append(time_signature_token)

        if effective_voices:
            ordered_v = [v for v in CANONICAL_VOICES if v in set(effective_voices)]
            effective_voices = ordered_v
            for v in ordered_v:
                has_tok = VOICE_TO_HAS_TOKEN.get(v)
                if _can_emit_cond(has_tok):
                    header_tokens_base.append(has_tok)  # type: ignore[arg-type]
        else:
            auto_ensemble_mode = True
            auto_header_prefix = list(header_tokens_base)

        if _can_emit_cond(section_token):
            prefix_body.append(section_token)  # type: ignore[arg-type]
        prefix_body.append("BAR")

    active_voice_focus = effective_voices[0] if len(effective_voices) == 1 else None
    is_pure_drums = len(effective_voices) == 1 and effective_voices[0] == "VOICE_DRUMS_PERC"
    normalized_play_mode = str(play_mode or "poly").lower()
    if normalized_play_mode not in ("poly", "melodic", "chords", "mono"):
        normalized_play_mode = "poly"
    if is_pure_drums:
        normalized_play_mode = "poly"
    elif normalized_play_mode == "mono" and len(effective_voices) != 1:
        normalized_play_mode = "melodic"

    clamped_min_p = max(0, min(127, int(min_pitch)))
    clamped_max_p = max(clamped_min_p + 12, min(127, int(max_pitch)))
    effective_key_for_scale = key_token
    eff_timesig_tok = time_signature_token
    if used_seed_song:
        effective_key_for_scale = next((t for t in header_tokens_base if t.startswith("KEY_")), key_token)
        eff_timesig_tok = next((t for t in header_tokens_base if t.startswith("TIMESIG_")), time_signature_token)

    clamped_bars = max(2, min(64, int(target_bars)))
    rep_pen = max(1.0, min(1.5, float(repetition_penalty)))
    n_cands = max(1, min(4, int(num_candidates)))

    # 2. Kandidaten generieren & den musikalisch stärksten auswählen (Best-of-N)
    candidates: list[dict[str, Any]] = []
    for c_idx in range(n_cands):
        rng_gen: torch.Generator | None = None
        if seed is not None:
            rng_gen = torch.Generator(device="cpu")
            rng_gen.manual_seed(int(seed) + c_idx * 9973)

        cand = _run_single_candidate(
            model=model,
            device=device,
            use_bf16=use_bf16,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            observed_header_tokens=observed_header_tokens,
            header_tokens_base=header_tokens_base,
            prefix_body=prefix_body,
            auto_ensemble_mode=auto_ensemble_mode,
            auto_header_prefix=auto_header_prefix,
            seed_has_tokens=seed_has_tokens if norm_seed_mode == "expand" else [],
            type_token=eff_type_token,
            genre_token=genre_token,
            include_drums=norm_include_drums,
            effective_voices=effective_voices,
            used_seed_song=used_seed_song,
            seed_bars_count=actual_seed_bars,
            seed_mode=norm_seed_mode,
            normalized_play_mode=normalized_play_mode,
            clamped_min_p=clamped_min_p,
            clamped_max_p=clamped_max_p,
            effective_key_for_scale=effective_key_for_scale,
            eff_timesig_tok=eff_timesig_tok,
            scale_lock=bool(scale_lock),
            clamped_bars=clamped_bars,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            rep_pen=rep_pen,
            rng_gen=rng_gen,
        )
        candidates.append(cand)

    best_cand = max(candidates, key=lambda c: float(c["quality"]["score"]))
    generated_ids: list[int] = best_cand["generated_ids"]
    tokens_str: list[str] = best_cand["tokens_str"]
    header_tokens: list[str] = best_cand["header_tokens"]
    auto_selected_voices: list[str] = best_cand["auto_selected_voices"]
    bars_seen: int = best_cand["bars_seen"]
    quality_summary: dict[str, Any] = dict(best_cand["quality"])
    quality_summary["candidates_evaluated"] = n_cands
    quality_summary["candidate_scores"] = [round(float(c["quality"]["score"]), 1) for c in candidates]

    midi_obj = detokenize_to_midi(tokens_str, ppqn=480)

    # Monophon-Nachbearbeitung: überlappende Noten sauber kürzen
    if normalized_play_mode == "mono" and len(best_cand["target_voices"]) == 1:
        for tr in midi_obj.tracks[1:]:
            abs_t = 0
            raw_events: list[tuple[int, Any]] = []
            for m in tr:
                abs_t += m.time
                raw_events.append((abs_t, m))

            cleaned: list[tuple[int, Any]] = []
            current_pitch: int | None = None
            current_ch = 0
            for t_ev, m in raw_events:
                if m.type == "note_on" and m.velocity > 0:
                    if current_pitch is not None:
                        cleaned.append(
                            (t_ev, mido.Message("note_off", note=current_pitch, velocity=0, channel=current_ch, time=0))
                        )
                    current_pitch = m.note
                    current_ch = m.channel
                    cleaned.append((t_ev, m))
                elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                    if current_pitch == m.note:
                        cleaned.append((t_ev, m))
                        current_pitch = None
                else:
                    cleaned.append((t_ev, m))

            tr.clear()
            last_t = 0
            for t_ev, m in cleaned:
                delta = max(0, t_ev - last_t)
                last_t = t_ev
                tr.append(m.copy(time=delta))

    # Statistiken ermitteln
    total_notes = 0
    active_voices: list[dict[str, Any]] = []
    for tr in midi_obj.tracks[1:]:
        n_cnt = sum(1 for m in tr if m.type == "note_on" and m.velocity > 0)
        if n_cnt > 0:
            total_notes += n_cnt
            active_voices.append({"name": tr.name, "note_count": n_cnt})

    cfg = load_workspace_config()
    eval_dir = Path(output_dir) if output_dir else cfg.evaluation_dir
    eval_dir.mkdir(parents=True, exist_ok=True)

    ts_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_slug = _safe_filename_slug(ckpt_file.parent.name)
    ckpt_slug = _safe_filename_slug(ckpt_file.stem)
    eff_genre_tok = (
        next((t for t in header_tokens if t.startswith("GENRE_")), genre_token)
        if used_seed_song
        else genre_token
    )
    eff_key_tok = effective_key_for_scale if used_seed_song else key_token
    genre_slug = _safe_filename_slug(eff_genre_tok.replace("GENRE_", "").lower())
    key_slug = _safe_filename_slug(eff_key_tok.replace("KEY_", ""))
    focus_slug = (
        f"_{_safe_filename_slug(active_voice_focus.replace('VOICE_', '').lower())}"
        if active_voice_focus
        else ""
    )
    seed_slug = "_seed_kit" if (used_seed_song and norm_seed_mode == "expand") else ("_seed" if used_seed_song else "")
    mode_slug = (
        f"_{normalized_play_mode}"
        if normalized_play_mode in ("mono", "melodic", "chords")
        else ""
    )
    filename = f"{ts_stamp}_{run_slug}_{ckpt_slug}_{genre_slug}_{key_slug}{focus_slug}{seed_slug}{mode_slug}.mid"
    out_midi = eval_dir / filename
    midi_obj.save(str(out_midi))

    elapsed_sec = round(time.time() - t0, 2)
    gen_meta = {
        "filename": filename,
        "midi_path": str(out_midi),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_file),
        "run_name": ckpt_file.parent.name,
        "checkpoint_name": ckpt_file.name,
        "checkpoint_step": loaded["step"],
        "checkpoint_val_loss": loaded["best_val_loss"],
        "prompt": {
            "type": eff_type_token,
            "tier": tier_token,
            "genre": genre_token,
            "moods": mood_tokens or [],
            "key": key_token,
            "tempo_bpm": tempo_bpm,
            "time_signature": time_signature_token,
            "section": section_token,
            "voice_focus": active_voice_focus,
            "allowed_voices": effective_voices,
            "auto_selected_voices": auto_selected_voices,
            "play_mode": normalized_play_mode,
            "include_drums": norm_include_drums,
            "seed_mode": norm_seed_mode if used_seed_song else None,
            "min_pitch": clamped_min_p,
            "max_pitch": clamped_max_p,
            "scale_lock": bool(scale_lock),
            "seed_song": used_seed_song,
            "seed_bars": seed_bars if used_seed_song else 0,
            "skipped_untrained_tokens": skipped_untrained,
        },
        "sampling": {
            "target_bars": clamped_bars,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": rep_pen,
            "num_candidates": n_cands,
            "seed": seed,
        },
        "quality": quality_summary,
        "stats": {
            "generated_tokens": len(generated_ids),
            "bars": bars_seen,
            "total_notes": total_notes,
            "track_count": len(active_voices),
            "voices": active_voices,
            "duration_sec": round(float(midi_obj.length), 1),
            "generation_time_sec": elapsed_sec,
            "size_bytes": out_midi.stat().st_size,
        },
        "header_tokens": header_tokens,
    }

    meta_path = eval_dir / f"{out_midi.stem}.gen.json"
    meta_path.write_text(json.dumps(gen_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return gen_meta


def list_generated_midis(eval_dir: Path | None = None) -> list[dict[str, Any]]:
    cfg = load_workspace_config()
    root = eval_dir or cfg.evaluation_dir
    if not root.exists():
        return []

    items: list[dict[str, Any]] = []
    for p in sorted(root.glob("*.mid")):
        meta_path = root / f"{p.stem}.gen.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                data["filename"] = p.name
                data["midi_path"] = str(p)
                items.append(data)
                continue
            except Exception:
                pass
        st = p.stat()
        items.append(
            {
                "filename": p.name,
                "midi_path": str(p),
                "created_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                "run_name": "unbekannt",
                "checkpoint_name": "-",
                "prompt": {},
                "sampling": {},
                "stats": {"size_bytes": st.st_size},
            }
        )

    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return items


def delete_generated_midi(filename: str, eval_dir: Path | None = None) -> bool:
    cfg = load_workspace_config()
    root = (eval_dir or cfg.evaluation_dir).resolve()
    safe_name = Path(filename).name
    target = (root / safe_name).resolve()
    if root not in target.parents or not target.exists():
        return False
    target.unlink()
    meta_file = root / f"{target.stem}.gen.json"
    if meta_file.exists():
        meta_file.unlink()
    return True
