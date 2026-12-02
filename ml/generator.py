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
    CANONICAL_KEYS,
    CANONICAL_MOODS,
    CANONICAL_SECTIONS,
    CANONICAL_TEMPOS,
    CANONICAL_TIMESIGS,
    CANONICAL_VOICES,
    TONIC_NAMES,
    VOICE_LABELS_DE,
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

    _MODEL_CACHE.update(
        {
            "path": str(ckpt_path),
            "mtime_ns": mtime_ns,
            "model": model,
            "device": device,
            "token_to_id": token_to_id,
            "id_to_token": id_to_token,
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
) -> int:
    logits = logits.float().clone()

    # Sanfte Repetition Penalty (nur auf kürzlich gespielte Tonhöhen, nie auf BAR/POS/VOICE!)
    if repetition_penalty > 1.0 and penalize_ids:
        for pid in set(penalize_ids):
            if 0 <= pid < logits.size(0):
                val = logits[pid]
                logits[pid] = val / repetition_penalty if val > 0 else val * repetition_penalty

    for fid in forbidden_ids:
        if 0 <= fid < logits.size(0):
            logits[fid] = -float("inf")

    temp = max(0.05, float(temperature))
    logits = logits / temp

    if top_k > 0 and top_k < logits.size(0):
        vals, _ = torch.topk(logits, top_k)
        cutoff = vals[-1]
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


def _safe_filename_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())
    return slug.strip("_")[:32] or "midi"


def get_generation_options() -> dict[str, Any]:
    """Liefert alle wählbaren Prompt-Optionen für das Generieren-UI."""
    return {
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
                "label": k.replace("KEY_", "")
                .replace("CS_", "C# ")
                .replace("DS_", "D# ")
                .replace("FS_", "F# ")
                .replace("GS_", "G# ")
                .replace("AS_", "A# ")
                .replace("_MAJ", " Major")
                .replace("_MIN", " Minor")
                .replace("_", " "),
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
    genre_token: str = "GENRE_ORCHESTRAL",
    mood_tokens: list[str] | None = None,
    key_token: str = "KEY_E_MIN",
    tempo_bpm: int = 100,
    time_signature_token: str = "TIMESIG_4_4",
    section_token: str | None = "SECTION_INTRO",
    voice_focus: str | None = None,
    allowed_voices: list[str] | None = None,
    play_mode: str = "poly",  # poly | mono
    min_pitch: int = 24,
    max_pitch: int = 96,
    scale_lock: bool = False,
    target_bars: int = 16,
    temperature: float = 0.95,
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

    if seed is not None:
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    # 1. Prompt / Seed-Tokens zusammenbauen
    used_seed_song: str | None = None
    header_tokens: list[str] = []
    prefix_body: list[str] = []

    if seed_midi_path and Path(seed_midi_path).exists():
        sp = Path(seed_midi_path)
        txt_p = sp.with_suffix(".txt")
        meta = load_sidecar_yaml(txt_p if txt_p.exists() else None)
        tok_seed = tokenize_midi_file(sp, meta)
        header_tokens = list(tok_seed.header_tokens)
        n_seed = max(1, min(int(seed_bars), max(1, len(tok_seed.bar_offsets) - 1)))
        if len(tok_seed.bar_offsets) > n_seed:
            cut_idx = tok_seed.bar_offsets[n_seed]
            prefix_body = tok_seed.all_tokens[len(header_tokens) : cut_idx]
        else:
            prefix_body = list(tok_seed.body_tokens[:-1])  # ohne EOS
        used_seed_song = sp.name
    else:
        header_tokens = ["BOS"]
        if genre_token in token_to_id:
            header_tokens.append(genre_token)
        for m in (mood_tokens or [])[:3]:
            if m in token_to_id:
                header_tokens.append(m)
        if key_token in token_to_id:
            header_tokens.append(key_token)
        tempo_tok = normalize_tempo_token(tempo_bpm)
        if tempo_tok in token_to_id:
            header_tokens.append(tempo_tok)
        if time_signature_token in token_to_id:
            header_tokens.append(time_signature_token)

        if section_token and section_token in token_to_id:
            prefix_body.append(section_token)
        prefix_body.append("BAR")

    header_ids = [token_to_id[t] for t in header_tokens if t in token_to_id]
    generated_ids = list(header_ids) + [token_to_id[t] for t in prefix_body if t in token_to_id]

    # Tokens, die im Musik-Körper niemals generiert werden dürfen (Special & Header)
    pad_id = token_to_id.get("PAD", 0)
    bos_id = token_to_id.get("BOS", 1)
    eos_id = token_to_id.get("EOS", 2)
    unk_id = token_to_id.get("UNK", 3)
    bar_id = token_to_id.get("BAR", -1)

    pitch_ids = [tid for tok, tid in token_to_id.items() if tok.startswith("PITCH_")]
    drum_ids = [tid for tok, tid in token_to_id.items() if tok.startswith("DRUM_")]
    pos_id_set = {tid for tok, tid in token_to_id.items() if tok.startswith("POS_")}
    pitch_id_set = set(pitch_ids)
    dur_id_set = {tid for tok, tid in token_to_id.items() if tok.startswith("DUR_")}

    forbidden_body_ids = [pad_id, bos_id, unk_id]
    for tok, tid in token_to_id.items():
        if tok.startswith(("GENRE_", "MOOD_", "KEY_", "TEMPO_", "TIMESIG_")):
            forbidden_body_ids.append(tid)

    # Optionaler Stimmen-Fokus: 1 Instrument ODER ausgewählte Instrument-Gruppe
    effective_voices: list[str] = []
    if allowed_voices:
        effective_voices = [v for v in allowed_voices if v in token_to_id and v.startswith("VOICE_")]
    elif voice_focus and voice_focus in token_to_id:
        effective_voices = [voice_focus]

    active_voice_focus = effective_voices[0] if len(effective_voices) == 1 else None
    is_mono_mode = (
        play_mode == "mono"
        and len(effective_voices) == 1
        and effective_voices[0] != "VOICE_DRUMS_PERC"
    )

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

    # Tonumfang-Leitplanke (Min/Max MIDI-Tonhöhe, betrifft nur melodische PITCH_*-Tokens!)
    clamped_min_p = max(0, min(127, int(min_pitch)))
    clamped_max_p = max(clamped_min_p + 12, min(127, int(max_pitch)))
    effective_key_for_scale = key_token
    if used_seed_song:
        # Falls Seed-Song genutzt wird, dessen echte Tonart aus der Kopfzeile verwenden
        seed_key_tok = next((t for t in header_tokens if t.startswith("KEY_")), key_token)
        effective_key_for_scale = seed_key_tok
    scale_pcs = _scale_pitch_classes_for_key(effective_key_for_scale) if scale_lock else None

    for p in range(128):
        pid = token_to_id.get(f"PITCH_{p}")
        if pid is None:
            continue
        if p < clamped_min_p or p > clamped_max_p:
            forbidden_body_ids.append(pid)
        elif scale_pcs is not None and (p % 12) not in scale_pcs:
            forbidden_body_ids.append(pid)

    ctx_len = model.cfg.context_len
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    clamped_bars = max(2, min(64, int(target_bars)))
    # Zähle bereits vorhandene BARs im Prefix
    bars_seen = sum(1 for tid in generated_ids if tid == bar_id)
    target_total_bars = bars_seen + clamped_bars if used_seed_song else clamped_bars
    tokens_per_bar_budget = 140 if len(effective_voices) == 1 else 260
    max_new_tokens = min(6000, max(512, clamped_bars * tokens_per_bar_budget))

    with torch.no_grad():
        # Schnelle KV-Cache-Inferenz: Prefill einmalig, danach je Token nur 1 einzelner Step!
        kv_caches = None
        cache_len = 0
        mono_note_done_at_pos = False
        recent_pitch_ids: list[int] = []
        rep_pen = max(1.0, min(1.5, float(repetition_penalty)))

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
            # EOS erst erlauben, wenn mindestens die Hälfte der Ziel-Takte erzeugt wurde
            step_forbidden = list(forbidden_body_ids)
            if bars_seen < max(2, target_total_bars // 2):
                step_forbidden.append(eos_id)
            # Im Monophon-Modus maximal 1 Note je Takt-Position zulassen (keine Akkord-Stapel!)
            if is_mono_mode and mono_note_done_at_pos:
                step_forbidden.extend(pitch_ids)

            next_id = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                forbidden_ids=step_forbidden,
                repetition_penalty=rep_pen,
                penalize_ids=recent_pitch_ids[-12:] if rep_pen > 1.0 else None,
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
            elif next_id in pos_id_set:
                mono_note_done_at_pos = False
            elif next_id in pitch_id_set:
                mono_note_done_at_pos = True
                recent_pitch_ids.append(next_id)
                if len(recent_pitch_ids) > 24:
                    recent_pitch_ids.pop(0)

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
    genre_slug = _safe_filename_slug(genre_token.replace("GENRE_", "").lower())
    key_slug = _safe_filename_slug(key_token.replace("KEY_", ""))
    focus_slug = (
        f"_{_safe_filename_slug(active_voice_focus.replace('VOICE_', '').lower())}"
        if active_voice_focus
        else ""
    )
    mode_slug = "_mono" if is_mono_mode else ""
    filename = f"{ts_stamp}_{run_slug}_{ckpt_slug}_{genre_slug}_{key_slug}{focus_slug}{mode_slug}.mid"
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
            "genre": genre_token,
            "moods": mood_tokens or [],
            "key": key_token,
            "tempo_bpm": tempo_bpm,
            "time_signature": time_signature_token,
            "section": section_token,
            "voice_focus": active_voice_focus,
            "allowed_voices": effective_voices,
            "play_mode": "mono" if is_mono_mode else "poly",
            "min_pitch": clamped_min_p,
            "max_pitch": clamped_max_p,
            "scale_lock": bool(scale_lock),
            "seed_song": used_seed_song,
            "seed_bars": seed_bars if used_seed_song else 0,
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
