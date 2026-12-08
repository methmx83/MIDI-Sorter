"""Scanner & Qualitätsprüfung für MIDI + `.txt`-Sidecar-Ordner."""

from __future__ import annotations

import hashlib
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import mido

from .library_analyzer import (
    compute_phrase_group_id,
    infer_genre_from_path,
    parse_bpm_from_text,
    parse_key_from_text,
    should_skip_directory,
)
from .tokenizer import (
    VOICE_LABELS_DE,
    load_sidecar_yaml,
    map_track_to_voice,
    normalize_genre_token,
    normalize_key_token,
    normalize_tempo_token,
)

LARGE_LIBRARY_THRESHOLD = 500

# Einfacher In-Memory-Cache nach (path, mtime_ns, size) für rasantes Neu-Scannen
_SCAN_CACHE: dict[tuple[str, int, int, int, int], dict[str, Any]] = {}

# Muster für Spuren, die fälschlich per Fallback auf "Acoustic Grand Piano" / keys gelandet sind
_SUSPECT_NON_PIANO_RE = re.compile(
    r"\b(kick|kicksample|snare|hihat|hat|clap|rims?|piatti|tamborine|tambourine|"
    r"cymbal|crash|taiko|timp|dhol|djun|tompete|tromp|tromb|horn|brass|cello|viol|choir|ch\b)\b",
    re.IGNORECASE,
)


def _quick_midi_stats(midi_path: Path) -> dict[str, Any]:
    """Liest Notenanzahl, Spuren, PPQN, Dauer, BPM und Taktanzahl schnell per mido ein."""
    mf = mido.MidiFile(str(midi_path))
    ppqn = max(1, mf.ticks_per_beat)
    total_notes = 0
    active_tracks = 0
    max_tick = 0
    tempos: list[tuple[int, int]] = []  # (tick, microseconds_per_beat)
    first_bpm: float | None = None
    first_ts = "4/4"
    ts_num, ts_den = 4, 4
    saw_ts = False

    for track in mf.tracks:
        abs_tick = 0
        tr_notes = 0
        for msg in track:
            abs_tick += msg.time
            if msg.is_meta:
                if msg.type == "set_tempo" and msg.tempo > 0:
                    tempos.append((abs_tick, int(msg.tempo)))
                    if first_bpm is None:
                        first_bpm = 60_000_000.0 / msg.tempo
                elif msg.type == "time_signature" and not saw_ts:
                    ts_num = int(msg.numerator)
                    ts_den = int(msg.denominator)
                    first_ts = f"{ts_num}/{ts_den}"
                    saw_ts = True
            elif msg.type == "note_on" and msg.velocity > 0:
                tr_notes += 1
        if tr_notes > 0:
            active_tracks += 1
            total_notes += tr_notes
        if abs_tick > max_tick:
            max_tick = abs_tick

    ticks_per_bar = max(1.0, ppqn * ts_num * (4.0 / ts_den))
    bar_count = max(1, int(round(max_tick / ticks_per_bar))) if total_notes > 0 else 0

    # Dauer direkt aus den gesammelten Tempo-Events berechnen (viel schneller als mf.length!)
    if max_tick <= 0:
        duration_sec = 0.0
    elif not tempos:
        duration_sec = (max_tick / float(ppqn)) * 0.5  # Standard 120 BPM
    else:
        tempos.sort(key=lambda x: x[0])
        if tempos[0][0] > 0:
            tempos.insert(0, (0, 500_000))
        duration_sec = 0.0
        for idx_t, (t_start, us_per_beat) in enumerate(tempos):
            t_end = tempos[idx_t + 1][0] if idx_t + 1 < len(tempos) else max_tick
            if t_end > t_start:
                duration_sec += ((t_end - t_start) / float(ppqn)) * (us_per_beat / 1_000_000.0)

    return {
        "ppqn": ppqn,
        "track_count": len(mf.tracks),
        "active_tracks": active_tracks,
        "note_count": total_notes,
        "bar_count": bar_count,
        "duration_sec": round(duration_sec, 1),
        "midi_bpm": round(first_bpm) if first_bpm else None,
        "midi_time_signature": first_ts,
    }


def _scan_single_song(root: Path, midi_path: Path, txt_path: Path | None) -> dict[str, Any]:
    m_stat = midi_path.stat()
    t_mtime = txt_path.stat().st_mtime_ns if (txt_path and txt_path.exists()) else 0
    t_size = txt_path.stat().st_size if (txt_path and txt_path.exists()) else 0
    cache_key = (str(midi_path), m_stat.st_mtime_ns, m_stat.st_size, t_mtime, t_size)
    if cache_key in _SCAN_CACHE:
        return _SCAN_CACHE[cache_key]

    rel_midi = midi_path.relative_to(root).as_posix()
    rel_txt = txt_path.relative_to(root).as_posix() if (txt_path and txt_path.exists()) else None
    subfolder = midi_path.parent.relative_to(root).as_posix()
    if subfolder == ".":
        subfolder = ""

    meta = load_sidecar_yaml(txt_path) if rel_txt else {}
    warnings: list[dict[str, str]] = []

    try:
        midi_stats = _quick_midi_stats(midi_path)
        parse_error = None
    except Exception as exc:
        midi_stats = {
            "ppqn": 0,
            "track_count": 0,
            "active_tracks": 0,
            "note_count": 0,
            "bar_count": 0,
            "duration_sec": 0.0,
            "midi_bpm": None,
            "midi_time_signature": "4/4",
        }
        parse_error = str(exc)
        warnings.append(
            {
                "kind": "parse_error",
                "severity": "error",
                "message": f"MIDI konnte nicht gelesen werden: {parse_error}",
            }
        )

    if not rel_txt:
        # Für Library-MIDIs ohne .txt sauber aus Dateiname/Ordner vorbelegen
        inferred_key = parse_key_from_text(rel_midi)
        if inferred_key and not meta.get("tonart"):
            meta = dict(meta)
            meta["tonart"] = {"grundton": inferred_key[0], "modus": inferred_key[1], "sicherheit": "auto"}
        inferred_bpm = parse_bpm_from_text(rel_midi)
        if inferred_bpm and not meta.get("tempo_bpm"):
            meta = dict(meta)
            meta["tempo_bpm"] = round(inferred_bpm)
        if not meta.get("hauptstil"):
            meta = dict(meta)
            meta["hauptstil"] = infer_genre_from_path(rel_midi)
        warnings.append(
            {
                "kind": "missing_txt",
                "severity": "warning",
                "message": "Keine .txt-Metadatendatei (Auto-Erkennung über Ordner/Dateiname/Noten aktiv).",
            }
        )
    if midi_stats["note_count"] == 0 and not parse_error:
        warnings.append(
            {
                "kind": "empty_midi",
                "severity": "error",
                "message": "MIDI enthält keine Noten.",
            }
        )

    triage = str(meta.get("bearbeitungsstatus") or "offen").strip().lower()
    if triage in ("aussortieren", "aussortiert", "discard"):
        warnings.append(
            {
                "kind": "discarded",
                "severity": "info",
                "message": "Im MIDI-Sorter als „aussortieren“ markiert.",
            }
        )

    # Spur-Metadaten auswerten + auffällige Piano-Fallbacks erkennen
    track_metas = meta.get("spuren_metadaten") or []
    voice_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    suspect_tracks: list[str] = []

    for tm in track_metas:
        if not isinstance(tm, dict):
            continue
        fam = str(tm.get("instrumentenfamilie") or "unbekannt")
        art = str(tm.get("artikulation") or "")
        rol = str(tm.get("musikalische_rolle") or "")
        inst = str(tm.get("instrument") or "")
        sname = str(tm.get("spur") or "")
        confirmed = bool(tm.get("bestaetigt"))

        family_counts[fam] += 1
        voice = map_track_to_voice(fam, art, rol, sname)
        voice_counts[voice] += 1

        if not confirmed and inst == "Acoustic Grand Piano" and _SUSPECT_NON_PIANO_RE.search(sname):
            suspect_tracks.append(sname)

    if suspect_tracks:
        preview = ", ".join(suspect_tracks[:4])
        more = f" (+{len(suspect_tracks) - 4} weitere)" if len(suspect_tracks) > 4 else ""
        warnings.append(
            {
                "kind": "suspect_track_label",
                "severity": "info",
                "message": f"Spuren mit Auto-Fallback „Acoustic Grand Piano“ prüfen: {preview}{more}",
            }
        )

    tonart = meta.get("tonart") if isinstance(meta.get("tonart"), dict) else {}
    key_root = str(tonart.get("grundton") or "unbekannt")
    key_mode = str(tonart.get("modus") or "unbekannt")
    key_display = (
        f"{key_root} {key_mode}"
        if key_root not in ("unbekannt", "-", "") and key_mode not in ("unbekannt", "")
        else ("Percussion" if key_mode == "percussion" else "Unbekannt")
    )

    bpm_raw = meta.get("tempo_bpm")
    bpm_val: int | None = None
    if isinstance(bpm_raw, (int, float)):
        bpm_val = int(round(bpm_raw))
    elif midi_stats["midi_bpm"] is not None:
        bpm_val = int(midi_stats["midi_bpm"])

    comp_id = str(meta.get("composition_id") or "").strip()
    if not comp_id:
        digest = hashlib.sha1(rel_midi.encode("utf-8")).hexdigest()[:8]
        comp_id = f"cmp-{midi_path.stem.lower()}-{digest}"

    rating_raw = meta.get("meine_bewertung")
    rating: int | None = int(rating_raw) if isinstance(rating_raw, (int, float)) else None

    raw_genre = str(meta.get("hauptstil") or (subfolder.split("/")[0] if subfolder else "") or "Unbekannt").strip()
    # Einheitliche Schreibweise für saubere Verteilungs-Balken (z. B. orchestral -> Orchestral, HipHop -> Hip-Hop)
    _genre_low = raw_genre.lower()
    if _genre_low in ("hiphop", "hip-hop", "hip hop"):
        genre = "Hip-Hop"
    elif _genre_low == "orchestral":
        genre = "Orchestral"
    elif _genre_low == "hybrid orchestral":
        genre = "Hybrid Orchestral"
    elif _genre_low == "trap":
        genre = "Trap"
    elif _genre_low == "pop":
        genre = "Pop"
    elif _genre_low == "metal":
        genre = "Metal"
    else:
        genre = raw_genre or "Unbekannt"
    subgenres = [str(s) for s in (meta.get("substil") or []) if s]
    moods = [str(m) for m in (meta.get("stimmung") or []) if m]

    entry: dict[str, Any] = {
        "id": comp_id,
        "title": str(meta.get("titel") or midi_path.stem),
        "relative_midi_path": rel_midi,
        "relative_txt_path": rel_txt,
        "abs_midi_path": str(midi_path),
        "abs_txt_path": str(txt_path) if rel_txt else None,
        "subfolder": subfolder,
        "has_txt": bool(rel_txt),
        "size_bytes": m_stat.st_size,
        "origin": str(meta.get("herkunft") or "unbekannt"),
        "file_type": str(meta.get("dateityp") or "full_track"),
        "work_status": str(meta.get("status") or "unbekannt"),
        "triage": triage,
        "review_status": str(meta.get("pruefstatus") or "offen"),
        "genre": genre,
        "genre_token": normalize_genre_token(genre, subgenres),
        "subgenres": subgenres,
        "moods": moods,
        "rating": rating,
        "key_display": key_display,
        "key_token": normalize_key_token(tonart),
        "bpm": bpm_val,
        "tempo_token": normalize_tempo_token(bpm_val),
        "time_signature": str(meta.get("taktart") or midi_stats["midi_time_signature"]).split(" ")[0],
        "ppqn": midi_stats["ppqn"],
        "track_count": midi_stats["track_count"],
        "active_tracks": midi_stats["active_tracks"],
        "sidecar_track_count": len(track_metas),
        "note_count": midi_stats["note_count"],
        "bar_count": midi_stats["bar_count"],
        "duration_sec": midi_stats["duration_sec"],
        "voice_counts": dict(voice_counts),
        "family_counts": dict(family_counts),
        "warnings": warnings,
        "parse_error": parse_error,
    }

    _SCAN_CACHE[cache_key] = entry
    return entry


def scan_dataset_folder(raw_dir: str | Path) -> dict[str, Any]:
    """Scannt einen Rohdaten-Ordner rekursiv nach MIDI- & Sidecar-Paaren."""
    root = Path(raw_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Ordner nicht gefunden: {root}")

    midi_files: dict[tuple[str, str], str] = {}
    txt_files: dict[tuple[str, str], str] = {}

    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        # Backup-/Aussortiert-Ordner direkt beim Abstieg auslassen (musikalische "_Kit"-Ordner behalten!)
        dirnames[:] = [d for d in dirnames if not should_skip_directory(d)]
        for fname in filenames:
            low = fname.lower()
            if low.endswith(".mid") or low.endswith(".midi"):
                stem = low[:-4] if low.endswith(".mid") else low[:-5]
                midi_files[(dirpath, stem)] = os.path.join(dirpath, fname)
            elif low.endswith(".txt"):
                txt_files[(dirpath, low[:-4])] = os.path.join(dirpath, fname)

    # Schneller Library-Modus für große Ordner (> 500 MIDIs, z. B. 38.252 LIBRARY-MIDI!)
    if len(midi_files) > LARGE_LIBRARY_THRESHOLD:
        top_folder_counts: Counter[str] = Counter()
        subfolder_counts: Counter[str] = Counter()
        unique_groups: set[str] = set()
        by_top: dict[str, list[tuple[tuple[str, str], str]]] = {}
        paired_total = 0

        root_prefix = root_str.rstrip("\\/") + os.sep
        prefix_len = len(root_prefix)

        for k, mp_str in midi_files.items():
            if k in txt_files:
                paired_total += 1
            rel_native = mp_str[prefix_len:] if mp_str.startswith(root_prefix) else os.path.relpath(mp_str, root_str)
            rel_posix = rel_native.replace("\\", "/")
            parts = rel_posix.split("/")
            top = parts[0] if len(parts) > 1 else "(root)"
            top_folder_counts[top] += 1
            sub_k = "/".join(parts[:3]) if len(parts) > 2 else top
            subfolder_counts[sub_k] += 1
            unique_groups.add(compute_phrase_group_id(rel_posix))
            by_top.setdefault(top, []).append((k, mp_str))

        # 60 ausgewogene Stichproben aus allen Hauptordnern für den Token-Inspektor
        rng = random.Random(42)
        sample_pairs: list[tuple[tuple[str, str], str]] = []
        top_keys = sorted(by_top.keys())
        per_top = max(8, 60 // max(1, len(top_keys)))
        for tk in top_keys:
            bucket = by_top[tk]
            picked = rng.sample(bucket, min(per_top, len(bucket)))
            sample_pairs.extend(picked)

        sample_songs = [
            _scan_single_song(root, Path(mp_str), Path(txt_files[k]) if k in txt_files else None)
            for k, mp_str in sorted(sample_pairs, key=lambda kv: kv[1].lower())
        ]

        # Schätze Gesamtnoten/Takte aus der Stichprobe (transparent als Library-Modus markiert)
        avg_notes_s = sum(s["note_count"] for s in sample_songs) / max(1, len(sample_songs))
        avg_bars_s = sum(s["bar_count"] for s in sample_songs) / max(1, len(sample_songs))
        avg_dur_s = sum(s["duration_sec"] for s in sample_songs) / max(1, len(sample_songs))
        avg_tracks_s = sum(s["active_tracks"] for s in sample_songs) / max(1, len(sample_songs))

        return {
            "raw_dir": str(root),
            "is_large_library": True,
            "sample_count": len(sample_songs),
            "estimated_unique_phrases": len(unique_groups),
            "summary": {
                "total_midi": len(midi_files),
                "paired_with_txt": paired_total,
                "missing_txt": len(midi_files) - paired_total,
                "valid_for_training": len(midi_files),
                "orphaned_txt_count": 0,
                "total_notes": int(round(avg_notes_s * len(midi_files))),
                "total_bars": int(round(avg_bars_s * len(midi_files))),
                "total_duration_sec": round(avg_dur_s * len(midi_files), 1),
                "avg_tracks_per_song": round(avg_tracks_s, 1),
                "songs_with_warnings": 0,
                "songs_with_suspect_labels": 0,
            },
            "orphaned_txt": [],
            "distributions": {
                "genres": [
                    {"key": k, "label": k, "count": v} for k, v in top_folder_counts.most_common(12)
                ],
                "moods": [],
                "keys": [],
                "voices": [
                    {"key": k, "label": k, "count": v} for k, v in subfolder_counts.most_common(12)
                ],
                "ratings": [],
                "triage": [],
                "review_status": [],
            },
            "songs": sample_songs,
        }

    songs: list[dict[str, Any]] = []
    for key, mp_str in sorted(midi_files.items(), key=lambda kv: kv[1].lower()):
        tp_str = txt_files.get(key)
        songs.append(_scan_single_song(root, Path(mp_str), Path(tp_str) if tp_str else None))

    orphaned_txt: list[str] = []
    for key, tp_str in sorted(txt_files.items(), key=lambda kv: kv[1].lower()):
        if key not in midi_files:
            orphaned_txt.append(Path(tp_str).relative_to(root).as_posix())

    # Verteilungen & Kennzahlen aggregieren
    genre_dist: Counter[str] = Counter()
    mood_dist: Counter[str] = Counter()
    key_dist: Counter[str] = Counter()
    voice_dist: Counter[str] = Counter()
    rating_dist: Counter[str] = Counter()
    triage_dist: Counter[str] = Counter()
    review_dist: Counter[str] = Counter()

    total_notes = 0
    total_bars = 0
    total_duration_sec = 0.0
    total_active_tracks = 0
    paired_count = 0
    valid_count = 0
    warning_song_count = 0
    suspect_label_count = 0

    for s in songs:
        total_notes += s["note_count"]
        total_bars += s["bar_count"]
        total_duration_sec += s["duration_sec"]
        total_active_tracks += s["active_tracks"]
        if s["has_txt"]:
            paired_count += 1
        if not s["parse_error"] and s["note_count"] > 0 and s["triage"] not in ("aussortieren", "aussortiert", "discard"):
            valid_count += 1
        if s["warnings"]:
            warning_song_count += 1
        if any(w["kind"] == "suspect_track_label" for w in s["warnings"]):
            suspect_label_count += 1

        genre_dist[s["genre"]] += 1
        key_dist[s["key_display"]] += 1
        triage_dist[s["triage"]] += 1
        review_dist[s["review_status"]] += 1
        rating_dist[str(s["rating"]) if s["rating"] is not None else "ohne"] += 1
        for m in s["moods"]:
            mood_dist[m] += 1
        for v_tok, cnt in s["voice_counts"].items():
            voice_dist[v_tok] += cnt

    def _to_dist_list(counter: Counter[str], limit: int = 12, label_map: dict[str, str] | None = None) -> list[dict[str, Any]]:
        out = []
        for k, v in counter.most_common(limit):
            out.append(
                {
                    "key": k,
                    "label": label_map.get(k, k) if label_map else k,
                    "count": v,
                }
            )
        return out

    return {
        "raw_dir": str(root),
        "is_large_library": False,
        "sample_count": len(songs),
        "estimated_unique_phrases": len({s["id"] for s in songs}),
        "summary": {
            "total_midi": len(songs),
            "paired_with_txt": paired_count,
            "missing_txt": len(songs) - paired_count,
            "valid_for_training": valid_count,
            "orphaned_txt_count": len(orphaned_txt),
            "total_notes": total_notes,
            "total_bars": total_bars,
            "total_duration_sec": round(total_duration_sec, 1),
            "avg_tracks_per_song": round(total_active_tracks / len(songs), 1) if songs else 0.0,
            "songs_with_warnings": warning_song_count,
            "songs_with_suspect_labels": suspect_label_count,
        },
        "orphaned_txt": orphaned_txt,
        "distributions": {
            "genres": _to_dist_list(genre_dist, 12),
            "moods": _to_dist_list(mood_dist, 12),
            "keys": _to_dist_list(key_dist, 12),
            "voices": _to_dist_list(voice_dist, 13, VOICE_LABELS_DE),
            "ratings": _to_dist_list(rating_dist, 12),
            "triage": _to_dist_list(triage_dist, 6),
            "review_status": _to_dist_list(review_dist, 6),
        },
        "songs": songs,
    }
