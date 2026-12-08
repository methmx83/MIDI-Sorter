"""MIDI-Generator für trainierte Auftakt-AI-MIDI Transformer-Checkpoints.

Lädt `best.pt` / `latest.pt`, baut aus Genre, Moods, Tonart, Tempo und Taktart
die passende Bedingungs-Kopfzeile (oder optional einen Takt-Seed aus einem echten Song),
generiert autoregressiv auf der RTX 5090 (mit gleitendem Kontextfenster) und
wandelt die Token-Sequenz über `detokenize_to_midi` zurück in eine abspielbare `.mid`.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mido
import torch
import torch.nn.functional as F

from .config import load_workspace_config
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

# Einfacher 1-Slot-Cache für den zuletzt geladenen Checkpoint (blitzschnelle Folge-Generierungen!)
_MODEL_CACHE: dict[str, Any] = {
    "path": None,
    "mtime_ns": None,
    "model": None,
    "device": None,
    "token_to_id": None,
    "id_to_token": None,
    "observed_header_tokens": None,
    "tokenizer_version": "remi_plus_v1",
    "step": 0,
    "best_val_loss": None,
}


def _load_checkpoint_cached(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {ckpt_path}")

    mtime_ns = ckpt_path.stat().st_mtime_ns
    if _MODEL_CACHE["path"] == str(ckpt_path) and _MODEL_CACHE["mtime_ns"] == mtime_ns:
        return _MODEL_CACHE

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MidiTransformer(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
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


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    forbidden_ids: list[int],
    repetition_penalty: float = 1.0,
    penalize_ids: list[int] | None = None,
    logit_biases: dict[int, float] | None = None,
) -> int:
    logits = logits.float().clone()

    # Sanfte Repetition Penalty (nur auf kürzlich gespielte Tonhöhen, nie auf BAR/POS/VOICE!)
    if repetition_penalty > 1.0 and penalize_ids:
        for pid in set(penalize_ids):
            if 0 <= pid < logits.size(0):
                val = logits[pid]
                logits[pid] = val / repetition_penalty if val > 0 else val * repetition_penalty

    if logit_biases:
        for tid, delta in logit_biases.items():
            if 0 <= tid < logits.size(0):
                logits[tid] = logits[tid] + float(delta)

    for fid in forbidden_ids:
        if 0 <= fid < logits.size(0):
            logits[fid] = -float("inf")

    # Sicherheitsnetz: Falls alle Tokens blockiert wären, niemals crashen
    if not torch.isfinite(logits).any():
        return 2  # EOS

    temp = max(0.05, float(temperature))
    logits = logits / temp

    if top_k > 0 and top_k < logits.size(0):
        vals, _ = torch.topk(logits, top_k)
        cutoff = vals[-1]
        if torch.isfinite(cutoff):
            logits[logits < cutoff] = -float("inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        # Mindestens das wahrscheinlichste Token behalten
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        indices_to_remove = sorted_indices[remove_mask]
        logits[indices_to_remove] = -float("inf")

    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum().item() <= 0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1).item())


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
    min_pitch: int = 24,
    max_pitch: int = 96,
    scale_lock: bool = False,
    target_bars: int = 16,
    temperature: float = 0.90,
    top_p: float = 0.92,
    top_k: int = 48,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    seed_midi_path: str | None = None,
    seed_bars: int = 4,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generiert eine neue Mehrspur-MIDI-Datei und speichert sie inkl. Metadaten in evaluation/."""
    t0 = time.time()
    ckpt_file = Path(checkpoint_path)
    loaded = _load_checkpoint_cached(ckpt_file)

    model: MidiTransformer = loaded["model"]
    device: torch.device = loaded["device"]
    token_to_id: dict[str, int] = loaded["token_to_id"]
    id_to_token: dict[int, str] = loaded["id_to_token"]
    observed_header_tokens: set[str] | None = loaded.get("observed_header_tokens")

    if seed is not None:
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    # Optionaler Stimmen-Fokus vorab ermitteln (damit HAS_*-Header-Tokens sauber gesetzt werden!)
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

    # 1. Prompt / Seed-Tokens zusammenbauen
    used_seed_song: str | None = None
    header_tokens: list[str] = []
    prefix_body: list[str] = []
    auto_ensemble_mode = False

    if seed_midi_path and Path(seed_midi_path).exists():
        sp = Path(seed_midi_path)
        txt_p = sp.with_suffix(".txt")
        meta = load_sidecar_yaml(txt_p if txt_p.exists() else None)
        tok_seed = tokenize_midi_file(sp, meta)

        # Seed-Header sauber gegen tatsächlich trainierte Header-Tokens filtern!
        raw_seed_header = [t for t in tok_seed.header_tokens if t in token_to_id]
        seed_has_count = sum(1 for t in raw_seed_header if t.startswith("HAS_"))
        seed_genre = next((t for t in raw_seed_header if t.startswith("GENRE_")), "GENRE_OTHER")

        for tok in raw_seed_header:
            if tok == "BOS":
                header_tokens.append(tok)
                continue
            if observed_header_tokens is None or tok in observed_header_tokens:
                header_tokens.append(tok)
                continue

            # Untrainiertes TYPE_* (z. B. TYPE_OWN_SONG im Basismodell) sauber auf trainierten Mehrspur-Typ mappen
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
                        header_tokens.append(fb_t)
                        break
            elif tok.startswith("GENRE_"):
                skipped_untrained.append(tok)
                for fb_g in ("GENRE_ORCHESTRAL", "GENRE_CINEMATIC", "GENRE_OTHER"):
                    if fb_g in token_to_id and fb_g in observed_header_tokens:
                        header_tokens.append(fb_g)
                        break
            else:
                skipped_untrained.append(tok)

        n_seed = max(1, min(int(seed_bars), max(1, len(tok_seed.bar_offsets) - 1)))
        if len(tok_seed.bar_offsets) > n_seed:
            cut_idx = tok_seed.bar_offsets[n_seed]
            prefix_body = [t for t in tok_seed.all_tokens[len(tok_seed.header_tokens) : cut_idx] if t in token_to_id]
        else:
            prefix_body = [t for t in tok_seed.body_tokens[:-1] if t in token_to_id]
        used_seed_song = sp.name
    else:
        header_tokens = ["BOS"]
        if _can_emit_cond(type_token):
            header_tokens.append(type_token)  # type: ignore[arg-type]
        if _can_emit_cond(tier_token):
            header_tokens.append(tier_token)  # type: ignore[arg-type]
        if _can_emit_cond(genre_token):
            header_tokens.append(genre_token)
        elif genre_token in token_to_id and observed_header_tokens is not None:
            # Fallback auf ein tatsächlich trainiertes Genre
            for fb_g in ("GENRE_ORCHESTRAL", "GENRE_CINEMATIC", "GENRE_OTHER"):
                if fb_g in token_to_id and fb_g in observed_header_tokens:
                    header_tokens.append(fb_g)
                    break
        for m in (mood_tokens or [])[:3]:
            if _can_emit_cond(m):
                header_tokens.append(m)
        if key_token in token_to_id:
            header_tokens.append(key_token)
        tempo_tok = normalize_tempo_token(tempo_bpm)
        if tempo_tok in token_to_id:
            header_tokens.append(tempo_tok)
        if time_signature_token in token_to_id:
            header_tokens.append(time_signature_token)

        # In REMI+ v2: Besetzungs-Tokens (`HAS_*`) mitgeben — oder bei „Auto-Kit / Alle“ vom Modell selbst wählen lassen!
        if effective_voices:
            ordered_v = [v for v in CANONICAL_VOICES if v in set(effective_voices)]
            for v in ordered_v:
                has_tok = VOICE_TO_HAS_TOKEN.get(v)
                if _can_emit_cond(has_tok):
                    header_tokens.append(has_tok)  # type: ignore[arg-type]
        else:
            auto_ensemble_mode = True

        if _can_emit_cond(section_token):
            prefix_body.append(section_token)  # type: ignore[arg-type]
        prefix_body.append("BAR")

    ctx_len = model.cfg.context_len
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    pad_id = token_to_id.get("PAD", 0)
    bos_id = token_to_id.get("BOS", 1)
    eos_id = token_to_id.get("EOS", 2)
    unk_id = token_to_id.get("UNK", 3)
    bar_id = token_to_id.get("BAR", -1)

    # Auto-Besetzung für Voll-Arrangement / Kit-Arrangement:
    # Im Training hat JEDES Stück mindestens ein HAS_* vor BAR (Symphony Ø 6.1, Kit Ø 4.1 Stimmen).
    # Wenn keine Stimmen vorgegeben sind, lassen wir das Modell hier seine eigene Besetzung wählen!
    auto_selected_voices: list[str] = []
    if auto_ensemble_mode:
        available_has: list[tuple[int, str, int]] = []
        for idx_h, h_tok in enumerate(CANONICAL_HAS_VOICES):
            h_id = token_to_id.get(h_tok)
            if h_id is None:
                continue
            if observed_header_tokens is not None and h_tok not in observed_header_tokens:
                continue
            available_has.append((idx_h, h_tok, h_id))

        if available_has:
            is_multi_type = type_token in ("TYPE_SYMPHONY", "TYPE_KIT_ARRANGEMENT", "TYPE_OWN_SONG", None)
            min_auto_v = 3 if is_multi_type else 1
            max_auto_v = 6 if type_token == "TYPE_KIT_ARRANGEMENT" else (7 if is_multi_type else 2)
            min_auto_v = min(min_auto_v, len(available_has))
            max_auto_v = min(max_auto_v, len(available_has))

            cur_header_ids = [token_to_id[t] for t in header_tokens if t in token_to_id]
            picked_indices: list[int] = []
            picked_has_toks: list[str] = []
            vocab_size = len(token_to_id)

            with torch.no_grad():
                for _h_step in range(max_auto_v + 1):
                    inp = torch.tensor([cur_header_ids], dtype=torch.long, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                        logits, _ = model.forward_cached(inp, kv_caches=None)
                    h_logits = logits[0, -1, :]

                    last_idx = picked_indices[-1] if picked_indices else -1
                    need_after = max(0, min_auto_v - len(picked_indices) - 1)
                    # Bevorzugt aufsteigende kanonische Reihenfolge (wie im Training), mit Reserve für min_auto_v
                    cand_ids: list[int] = []
                    for pos_a, (idx_h, h_tok, h_id) in enumerate(available_has):
                        if idx_h <= last_idx:
                            continue
                        remaining_after = len(available_has) - 1 - pos_a
                        if remaining_after < need_after:
                            continue
                        # FX nicht als allererstes oder einziges Instrument ziehen, wenn anderes da ist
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
                    chosen_id = _sample_next_token(
                        h_logits,
                        temperature=max(0.75, min(1.05, float(temperature))),
                        top_k=min(12, len(allowed_step_ids)),
                        top_p=0.95,
                        forbidden_ids=forbid_h,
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

            for h_tok in picked_has_toks:
                header_tokens.append(h_tok)
                auto_selected_voices.append(h_tok.replace("HAS_", "VOICE_", 1))

    header_ids = [token_to_id[t] for t in header_tokens if t in token_to_id]
    generated_ids = list(header_ids) + [token_to_id[t] for t in prefix_body if t in token_to_id]

    pitch_ids = [tid for tok, tid in token_to_id.items() if tok.startswith("PITCH_")]
    pitch_id_to_midi: dict[int, int] = {}
    for tok, tid in token_to_id.items():
        if tok.startswith("PITCH_"):
            try:
                pitch_id_to_midi[tid] = int(tok.split("_")[1])
            except Exception:
                pass
    drum_ids = [tid for tok, tid in token_to_id.items() if tok.startswith("DRUM_")]
    pos_id_to_step: dict[int, int] = {}
    for tok, tid in token_to_id.items():
        if tok.startswith("POS_"):
            try:
                pos_id_to_step[tid] = int(tok.split("_")[1])
            except Exception:
                pass
    pos_id_set = set(pos_id_to_step.keys())
    pitch_id_set = set(pitch_ids)
    drum_id_set = set(drum_ids)
    voice_id_to_name = {tid: tok for tok, tid in token_to_id.items() if tok.startswith("VOICE_")}
    voice_id_set = set(voice_id_to_name.keys())
    vel_id_set = {tid for tok, tid in token_to_id.items() if tok.startswith("VEL_")}
    dur_id_to_steps: dict[int, int] = {}
    for tok, tid in token_to_id.items():
        if tok.startswith("DUR_"):
            try:
                dur_id_to_steps[tid] = int(tok.split("_")[1])
            except Exception:
                pass
    dur_id_set = set(dur_id_to_steps.keys())

    forbidden_body_ids = [pad_id, bos_id, unk_id]
    for tok, tid in token_to_id.items():
        if tok.startswith(("TYPE_", "TIER_", "GENRE_", "MOOD_", "KEY_", "TEMPO_", "TIMESIG_", "HAS_")):
            forbidden_body_ids.append(tid)

    active_voice_focus = effective_voices[0] if len(effective_voices) == 1 else None
    is_pure_drums = len(effective_voices) == 1 and effective_voices[0] == "VOICE_DRUMS_PERC"
    normalized_play_mode = str(play_mode or "poly").lower()
    if normalized_play_mode not in ("poly", "melodic", "chords", "mono"):
        normalized_play_mode = "poly"
    if is_pure_drums:
        normalized_play_mode = "poly"
    elif normalized_play_mode == "mono" and len(effective_voices) != 1:
        # Mono gilt nur für 1 Einzelinstrument; bei Mehrspur auf bewegt („melodic“) wechseln
        normalized_play_mode = "melodic"

    is_mono_mode = normalized_play_mode == "mono"
    is_melodic_mode = normalized_play_mode == "melodic"
    is_chords_mode = normalized_play_mode == "chords"

    if effective_voices:
        allowed_set = set(effective_voices)
        for tok, tid in token_to_id.items():
            if tok.startswith("VOICE_") and tok not in allowed_set:
                forbidden_body_ids.append(tid)
        if allowed_set == {"VOICE_DRUMS_PERC"}:
            forbidden_body_ids.extend(pitch_ids)
        elif "VOICE_DRUMS_PERC" not in allowed_set:
            forbidden_body_ids.extend(drum_ids)
        # Bei genau 1 Instrument starten wir direkt mit POS_0 + gewählter Stimme
        if len(effective_voices) == 1 and not used_seed_song:
            pos0_id = token_to_id.get("POS_0")
            v_id = token_to_id.get(effective_voices[0])
            if pos0_id is not None and v_id is not None:
                generated_ids.extend([pos0_id, v_id])
    elif auto_selected_voices:
        # Im Auto-Kit-/Voll-Arrangement-Modus strikt bei den selbst gewählten HAS_*-Stimmen bleiben
        auto_set = set(auto_selected_voices)
        for tok, tid in token_to_id.items():
            if tok.startswith("VOICE_") and tok not in auto_set:
                forbidden_body_ids.append(tid)
        if auto_set == {"VOICE_DRUMS_PERC"}:
            forbidden_body_ids.extend(pitch_ids)
        elif "VOICE_DRUMS_PERC" not in auto_set:
            forbidden_body_ids.extend(drum_ids)

    # Tonumfang-Leitplanke (Min/Max MIDI-Tonhöhe, betrifft nur melodische PITCH_*-Tokens!)
    clamped_min_p = max(0, min(127, int(min_pitch)))
    clamped_max_p = max(clamped_min_p + 12, min(127, int(max_pitch)))
    effective_key_for_scale = key_token
    eff_timesig_tok = time_signature_token
    if used_seed_song:
        # Falls Seed-Song genutzt wird, dessen echte Tonart & Taktart aus der Kopfzeile verwenden
        seed_key_tok = next((t for t in header_tokens if t.startswith("KEY_")), key_token)
        effective_key_for_scale = seed_key_tok
        eff_timesig_tok = next((t for t in header_tokens if t.startswith("TIMESIG_")), time_signature_token)
    scale_pcs = _scale_pitch_classes_for_key(effective_key_for_scale) if scale_lock else None

    for p in range(128):
        pid = token_to_id.get(f"PITCH_{p}")
        if pid is None:
            continue
        if p < clamped_min_p or p > clamped_max_p:
            forbidden_body_ids.append(pid)
        elif scale_pcs is not None and (p % 12) not in scale_pcs:
            forbidden_body_ids.append(pid)

    bar_max_pos, strong_chord_pos_set, min_melodic_pos = _bar_grid_for_timesig(eff_timesig_tok)
    non_chord_pos_ids = [
        tid for tid, step_val in pos_id_to_step.items() if step_val not in strong_chord_pos_set
    ]
    long_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val >= 48]
    med_long_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val >= 24]
    short_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val <= 6]
    tiny_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if d_val <= 5]
    singable_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if 6 <= d_val <= 36]
    sustained_melody_dur_ids = [tid for tid, d_val in dur_id_to_steps.items() if 12 <= d_val <= 36]
    mono_micro_pos_ids = [tid for tid, sv in pos_id_to_step.items() if sv % 3 != 0]

    clamped_bars = max(2, min(64, int(target_bars)))
    # Zähle bereits vorhandene BARs im Prefix
    bars_seen = sum(1 for tid in generated_ids if tid == bar_id)
    target_total_bars = bars_seen + clamped_bars if used_seed_song else clamped_bars

    # Dynamisches Token-Budget passend zur Stimmenanzahl (damit 6-Spur-Kits/Seeds nie bei Takt 5 abbrechen!)
    est_voice_count = len(effective_voices) or sum(1 for t in header_tokens if t.startswith("HAS_")) or 4
    if est_voice_count <= 1:
        tokens_per_bar_budget = 180
    elif est_voice_count <= 3:
        tokens_per_bar_budget = 380
    else:
        tokens_per_bar_budget = 680
    max_new_tokens = min(14000, max(512, clamped_bars * tokens_per_bar_budget))

    with torch.no_grad():
        # Schnelle KV-Cache-Inferenz: Prefill einmalig, danach je Token nur 1 einzelner Step!
        kv_caches = None
        cache_len = 0
        mono_note_done_at_pos = False
        recent_pitch_ids: list[int] = []
        recent_midi_pitches: list[int] = []
        recent_dur_ids: list[int] = []
        rep_pen = max(1.0, min(1.5, float(repetition_penalty)))

        # Grammatik- & Spielstil-Tracking für den laufenden Takt
        cur_bar_positions: list[int] = []
        cur_pos_step: int | None = None
        cur_voice_name: str | None = active_voice_focus
        notes_at_cur_pos = 0
        pitches_at_cur_pos: set[int] = set()
        cur_bar_pos_pitch_map: dict[int, int] = {}
        prev_bar_pos_pitch_map: dict[int, int] = {}
        prev2_bar_pos_pitch_map: dict[int, int] = {}

        # Falls Prefix bereits mit POS_0 + VOICE_* endet (Einzelinstrument), Zustand sauber initialisieren
        if not used_seed_song and len(effective_voices) == 1:
            if len(generated_ids) >= 2 and generated_ids[-2] in pos_id_to_step:
                cur_pos_step = pos_id_to_step[generated_ids[-2]]
                cur_bar_positions = [cur_pos_step]
            if generated_ids and generated_ids[-1] in voice_id_to_name:
                cur_voice_name = voice_id_to_name[generated_ids[-1]]

        for _step_idx in range(max_new_tokens):
            if kv_caches is None or cache_len >= ctx_len:
                # Prefill (am Start oder wenn das gleitende Fenster voll ist — Kopfzeile bleibt immer erhalten!)
                if len(generated_ids) <= ctx_len:
                    window = generated_ids
                else:
                    # 25% Luft lassen, damit der KV-Cache danach wieder hunderte Tokens schnell läuft
                    tail_budget = max(32, int(ctx_len * 0.75) - len(header_ids))
                    window = header_ids + generated_ids[-tail_budget:]
                inp = torch.tensor([window], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    logits, kv_caches = model.forward_cached(inp, kv_caches=None)
                cache_len = len(window)
            else:
                inp = torch.tensor([[generated_ids[-1]]], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    logits, kv_caches = model.forward_cached(inp, kv_caches=kv_caches)
                cache_len += 1

            next_logits = logits[0, -1, :]
            last_tid = generated_ids[-1] if generated_ids else -1
            step_forbidden = list(forbidden_body_ids)
            step_biases: dict[int, float] = {}

            # EOS erst erlauben, wenn mindestens die Hälfte der Ziel-Takte erzeugt wurde
            if bars_seen < max(2, target_total_bars // 2):
                step_forbidden.append(eos_id)

            # Grammatik-Zustand prüfen (niemals in VEL_* nach PITCH/DRUM eingreifen!)
            expecting_vel = last_tid in pitch_id_set or last_tid in drum_id_set
            expecting_dur = last_tid in vel_id_set
            in_note_boundary = last_tid in dur_id_set
            cur_is_drum_voice = cur_voice_name == "VOICE_DRUMS_PERC"

            if not expecting_vel and not expecting_dur:
                # Nach BAR, POS_* oder VOICE_* darf kein sofortiges BAR/EOS folgen (verhindert Leer-Takte)
                if last_tid in (bar_id,) or last_tid in pos_id_set or last_tid in voice_id_set:
                    if is_melodic_mode or is_chords_mode or is_mono_mode:
                        step_forbidden.append(bar_id)
                        step_forbidden.append(eos_id)

                # Im Monophon-Modus („Solo-Melodie“): 1 Note pro Position + singende Melodie statt 32stel-/Arp-Runs!
                if is_mono_mode:
                    if mono_note_done_at_pos:
                        step_forbidden.extend(pitch_ids)
                    # Keine 32stel-/Triolen-Mikro-Raster für saubere, singbare Phrasierung
                    step_forbidden.extend(mono_micro_pos_ids)

                    if in_note_boundary:
                        last_p = cur_bar_positions[-1] if cur_bar_positions else -1
                        # Mindestens 1 Achtel Abstand (6 Schritte) zur letzten Note -> verhindert 16tel/32stel-Läufe!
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
                            # Melodie nach ~6 Noten im Takt sanft atmen lassen statt den Takt vollzustopfen
                            step_biases[bar_id] = step_biases.get(bar_id, 0.0) + 1.4

                    if last_tid in pos_id_set or last_tid in voice_id_set:
                        # 1. Anti-Tonleiter-/Arp-Aufzug: Nach 3 Schritten in derselben Richtung sanfte Bogen-Umkehr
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
                            # 2. Anti-Ping-Pong-Arpeggio (A-B-A-B-Endlosschaukel aufbrechen)
                            if p_hist[3] == p_hist[1] and p_hist[2] == p_hist[0] and p_hist[3] != p_hist[2]:
                                pp_tid = token_to_id.get(f"PITCH_{p_hist[2]}")
                                if pp_tid is not None:
                                    step_biases[pp_tid] = step_biases.get(pp_tid, 0.0) - 3.0

                        # 3. Anti-1-Takt-Schleife: Wenn die letzten 2 Takte identisch waren, 3. Kopie sanft variieren
                        if (
                            cur_pos_step is not None
                            and prev_bar_pos_pitch_map
                            and prev_bar_pos_pitch_map == prev2_bar_pos_pitch_map
                            and cur_pos_step in prev_bar_pos_pitch_map
                        ):
                            rep_pid = prev_bar_pos_pitch_map[cur_pos_step]
                            step_biases[rep_pid] = step_biases.get(rep_pid, 0.0) - 2.2

                # Modus „Akkorde + Melodie“ (bewegt, wie 172012): verhindert reine 1-Pos-Block-Akkorde!
                elif is_melodic_mode and not cur_is_drum_voice:
                    if pitches_at_cur_pos:
                        step_forbidden.extend(pitches_at_cur_pos)
                    if in_note_boundary:
                        last_p = cur_bar_positions[-1] if cur_bar_positions else -1
                        # Keine gigantischen 9-Noten-Pad-Klumpen auf einem Schlag (max. 5 auf Beat 1, 4 danach)
                        pos_note_cap = 5 if (cur_pos_step == 0) else 4
                        if notes_at_cur_pos >= pos_note_cap:
                            step_forbidden.extend(pitch_ids)
                            if len(effective_voices) == 1:
                                step_forbidden.extend(voice_id_set)

                        # Mindestens min_melodic_pos verschiedene Takt-Positionen pro Takt erzwingen
                        has_future_pos = any(last_p < sv < bar_max_pos for sv in pos_id_to_step.values())
                        if len(cur_bar_positions) < min_melodic_pos and has_future_pos:
                            step_forbidden.append(bar_id)
                            step_forbidden.append(eos_id)
                            for tid_p, sv in pos_id_to_step.items():
                                if sv <= last_p or sv >= bar_max_pos:
                                    step_forbidden.append(tid_p)

                # Modus „Akkorde / Pads“ (ruhige Harmoniefolge, wie 171717 / 171641)
                elif is_chords_mode and not cur_is_drum_voice:
                    if pitches_at_cur_pos:
                        step_forbidden.extend(pitches_at_cur_pos)
                    # Nur starke Akkord-Schläge (z. B. Beat 1 & Beat 3 im 4/4) erlauben
                    step_forbidden.extend(non_chord_pos_ids)
                    if in_note_boundary and notes_at_cur_pos < 3 and cur_voice_name != "VOICE_BASS":
                        # Akkord auf mindestens 3 verschiedene Töne aufbauen
                        step_forbidden.append(bar_id)
                        step_forbidden.append(eos_id)
                        step_forbidden.extend(pos_id_set)
                        if len(effective_voices) == 1:
                            step_forbidden.extend(voice_id_set)
                        for pid in pitch_ids:
                            step_biases[pid] = step_biases.get(pid, 0.0) + 1.5

            elif expecting_dur and not cur_is_drum_voice:
                if is_mono_mode:
                    # Singende Melodie-Längen (Achtel bis punktierte Halbe) fördern, 32stel-/16tel-Runs stark bremsen
                    for did in tiny_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) - 5.0
                    for did in singable_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) + 1.2
                    # Nach zwei kurzen Achteln gern wieder eine längere, atmende Note ziehen
                    if len(recent_dur_ids) >= 2 and all(dur_id_to_steps.get(d, 12) <= 6 for d in recent_dur_ids[-2:]):
                        for did in sustained_melody_dur_ids:
                            step_biases[did] = step_biases.get(did, 0.0) + 1.4
                    # Nach 3 identischen Notenlängen sanft für rhythmische Abwechslung sorgen
                    if len(recent_dur_ids) >= 3 and len(set(recent_dur_ids[-3:])) == 1:
                        same_d = recent_dur_ids[-1]
                        step_biases[same_d] = step_biases.get(same_d, 0.0) - 2.0
                elif is_melodic_mode:
                    # Basston (1. Note auf Beat 1) darf liegenbleiben (wie in 172012!),
                    # aber Oberstimmen & Zwischenschläge sollen beweglich bleiben statt 2-Takt-Pads zu bilden
                    if cur_pos_step != 0 or notes_at_cur_pos >= 2:
                        for did in long_dur_ids:
                            step_biases[did] = step_biases.get(did, 0.0) - 2.8
                elif is_chords_mode:
                    for did in med_long_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) + 1.6
                    for did in short_dur_ids:
                        step_biases[did] = step_biases.get(did, 0.0) - 2.8

            next_id = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                forbidden_ids=step_forbidden,
                repetition_penalty=rep_pen if not expecting_vel and not expecting_dur else 1.0,
                penalize_ids=recent_pitch_ids[-12:] if (rep_pen > 1.0 and not expecting_vel and not expecting_dur) else None,
                logit_biases=step_biases if step_biases else None,
            )

            if next_id == eos_id:
                generated_ids.append(next_id)
                break

            if next_id == bar_id:
                # Wenn wir das Taktziel erreicht haben, sauber vor dem nächsten Takt beenden
                if bars_seen >= target_total_bars:
                    generated_ids.append(eos_id)
                    break
                bars_seen += 1
                mono_note_done_at_pos = False
                prev2_bar_pos_pitch_map = prev_bar_pos_pitch_map
                prev_bar_pos_pitch_map = cur_bar_pos_pitch_map
                cur_bar_pos_pitch_map = {}
                cur_bar_positions = []
                cur_pos_step = None
                notes_at_cur_pos = 0
                pitches_at_cur_pos.clear()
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
            elif next_id in pitch_id_set:
                mono_note_done_at_pos = True
                notes_at_cur_pos += 1
                pitches_at_cur_pos.add(next_id)
                if cur_pos_step is not None and cur_pos_step not in cur_bar_pos_pitch_map:
                    cur_bar_pos_pitch_map[cur_pos_step] = next_id
                recent_pitch_ids.append(next_id)
                if len(recent_pitch_ids) > 24:
                    recent_pitch_ids.pop(0)
                if next_id in pitch_id_to_midi:
                    recent_midi_pitches.append(pitch_id_to_midi[next_id])
                    if len(recent_midi_pitches) > 24:
                        recent_midi_pitches.pop(0)
            elif next_id in dur_id_set:
                recent_dur_ids.append(next_id)
                if len(recent_dur_ids) > 12:
                    recent_dur_ids.pop(0)

            generated_ids.append(next_id)

    tokens_str = [id_to_token.get(tid, "UNK") for tid in generated_ids]
    midi_obj = detokenize_to_midi(tokens_str, ppqn=480)

    # Monophon-Nachbearbeitung: überlappende Noten sauber kürzen, damit wirklich max. 1 Note gleichzeitig klingt
    if is_mono_mode:
        for tr in midi_obj.tracks[1:]:
            abs_t = 0
            raw_events: list[tuple[int, Any]] = []
            for m in tr:
                abs_t += m.time
                raw_events.append((abs_t, m))

            # Aktive Note tracken: startet eine neue Note, wird die vorherige sofort beendet
            cleaned: list[tuple[int, Any]] = []
            current_pitch: int | None = None
            current_ch = 0
            for t_ev, m in raw_events:
                if m.type == "note_on" and m.velocity > 0:
                    if current_pitch is not None:
                        cleaned.append((t_ev, mido.Message("note_off", note=current_pitch, velocity=0, channel=current_ch, time=0)))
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

    # Statistiken des generierten MIDIs ermitteln
    total_notes = 0
    active_voices: list[dict[str, Any]] = []
    for tr in midi_obj.tracks[1:]:
        n_cnt = sum(1 for m in tr if m.type == "note_on" and m.velocity > 0)
        if n_cnt > 0:
            total_notes += n_cnt
            active_voices.append({"name": tr.name, "note_count": n_cnt})

    # In X:\AI-FINETUNING\Auftakt-AI-MIDI\evaluation\ speichern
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
    seed_slug = "_seed" if used_seed_song else ""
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
            "type": type_token,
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
            "seed": seed,
        },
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
