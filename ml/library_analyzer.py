"""Automatische Metadaten-Erkennung & Transpositions-Deduplizierung für Library-MIDIs.

Wird genutzt, wenn MIDI-Dateien (z. B. aus LIBRARY-MIDI) keine `.txt`-Sidecar-Datei haben:
1. Genre-Erkennung aus dem Ordnerpfad (Orchestral, Cinematic, Trap, HipHop, ...)
2. Tonart-Erkennung aus Dateinamen (z. B. `D# Min`, `C_Minor`, `Amin`) mit Fallback
   auf schnelle Krumhansl-Schmuckler-Analyse direkt über das Noten-Histogramm
3. Tempo-Erkennung aus Dateinamen (`144 BPM`, `90BPM`, `70Bpm`), falls kein MIDI-Tempo-Event existiert
4. Intelligente Stimmen-Zuordnung (`VOICE_*`) aus Ordner + Spurname + GM-Programm +
   automatische Kurz/Lang-Erkennung (`_SHORT` vs. `_LONG`) über die mediane Notendauer!
5. Exakter & transpositions-invarianter Fingerabdruck zum Aussortieren von 24-Tonarten-Kopien
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from pathlib import Path
from typing import Any

from .tokenizer import TONIC_NAMES

# Krumhansl-Schmuckler Tonarten-Profile (C-Dur / c-Moll, 12 Halbtonklassen)
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

_KEY_ROOT_MAP = {
    "c": 0, "c#": 1, "cs": 1, "db": 1,
    "d": 2, "d#": 3, "ds": 3, "eb": 3,
    "e": 4,
    "f": 5, "f#": 6, "fs": 6, "gb": 6,
    "g": 7, "g#": 8, "gs": 8, "ab": 8,
    "a": 9, "a#": 10, "as": 10, "bb": 10,
    "b": 11, "h": 11,
}

# Erkennt z. B. "D# Min", "C_Minor", "Amin", "F#m", "A Maj", "_Dm ", "Fm "
_FILENAME_KEY_RE = re.compile(
    r"(?:^|[\s_\-\(])([A-Ga-g][#b]?)\s*_?\s*(minor|major|min|maj|moll|dur|m)(?=$|[\s_\-\)\.])",
    re.IGNORECASE,
)

# Erkennt z. B. "144 BPM", "90BPM", "70Bpm", "_160_C_Minor"
_FILENAME_BPM_RE = re.compile(r"(?:^|[\s_\-\(])(\d{2,3})\s*bpm(?=$|[\s_\-\)\.])", re.IGNORECASE)
_FILENAME_TEMPO_NUM_RE = re.compile(r"_(\d{2,3})_[A-Ga-g][#b]?_(?:Min|Maj|Minor|Major)", re.IGNORECASE)
_KEY_SUFFIX_GROUP_RE = re.compile(r"(?:[_-]\d{1,2}|\s*-\s*[A-Ga-g][#b]?\s*(?:min|maj|minor|major))$", re.IGNORECASE)


def infer_genre_from_path(relative_path: str) -> str:
    low = relative_path.replace("\\", "/").lower()
    parts = [p for p in low.split("/") if p]
    first = parts[0] if parts else ""
    if "hybrid" in low or first == "cinematic" or "cinematic" in first:
        return "Hybrid Orchestral"
    if first == "orchestral" or "orchestr" in low:
        return "Orchestral"
    if first == "trap" or "trap" in low or "drill" in low:
        return "Trap"
    if first in ("hiphop", "hip-hop", "hip_hop") or "hip hop" in low or "hiphop" in low or "boom" in low:
        return "Hip-Hop"
    if "pop" in first:
        return "Pop"
    if "metal" in first or "rock" in first:
        return "Metal"
    if "jazz" in first or "bigband" in first:
        return "Jazz"
    return "Orchestral"


def parse_key_from_text(text: str) -> tuple[str, str] | None:
    """Sucht eine explizite Tonart im Dateinamen/Pfad, gibt (grundton, 'major'|'minor') zurück."""
    m = _FILENAME_KEY_RE.search(text)
    if not m:
        return None
    raw_root = m.group(1).lower()
    raw_mode = m.group(2).lower()
    # Ein einzelnes "m" nur akzeptieren wenn es direkt am Grundton klebt oder eindeutiges Trennzeichen hat
    semi = _KEY_ROOT_MAP.get(raw_root)
    if semi is None:
        return None
    tonic_display = TONIC_NAMES[semi].replace("S", "#")
    mode = "minor" if raw_mode in ("minor", "min", "moll", "m") else "major"
    return tonic_display, mode


def detect_key_krumhansl(notes_pitch_dur: list[tuple[int, float]]) -> tuple[str, str] | None:
    """Schnelle Krumhansl-Schmuckler Tonart-Erkennung über gewichtete Halbtonklassen."""
    if len(notes_pitch_dur) < 3:
        return None
    hist = [0.0] * 12
    for pitch, dur in notes_pitch_dur:
        hist[pitch % 12] += max(0.05, float(dur))
    total = sum(hist)
    if total <= 0:
        return None

    mean_h = total / 12.0
    var_h = sum((v - mean_h) ** 2 for v in hist)
    if var_h <= 1e-9:
        return None
    std_h = math.sqrt(var_h)

    best_score = -2.0
    best_root = 0
    best_mode = "minor"

    for root in range(12):
        for mode, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            mean_p = sum(prof) / 12.0
            cov = 0.0
            var_p = 0.0
            for i in range(12):
                p_val = prof[(i - root) % 12] - mean_p
                h_val = hist[i] - mean_h
                cov += p_val * h_val
                var_p += p_val * p_val
            corr = cov / (std_h * math.sqrt(var_p) + 1e-9)
            if corr > best_score:
                best_score = corr
                best_root = root
                best_mode = mode

    if best_score < 0.25:
        return None
    tonic_display = TONIC_NAMES[best_root].replace("S", "#")
    return tonic_display, best_mode


def parse_bpm_from_text(text: str) -> float | None:
    m = _FILENAME_BPM_RE.search(text)
    if m:
        val = int(m.group(1))
        if 40 <= val <= 220:
            return float(val)
    m2 = _FILENAME_TEMPO_NUM_RE.search(text)
    if m2:
        val = int(m2.group(1))
        if 40 <= val <= 220:
            return float(val)
    return None


def _gm_program_to_family(program: int | None) -> str | None:
    if program is None or program <= 0:
        return None
    if 0 <= program <= 7:
        return "keys"
    if 8 <= program <= 15:
        return "keys"
    if 16 <= program <= 23:
        return "keys"
    if 24 <= program <= 31:
        return "guitar_plucked"
    if 32 <= program <= 39:
        return "bass"
    if 40 <= program <= 51:
        return "strings"
    if 52 <= program <= 55:
        return "choir_vocal"
    if 56 <= program <= 63:
        return "brass"
    if 64 <= program <= 79:
        return "woodwinds"
    if 80 <= program <= 103:
        return "synth"
    if 104 <= program <= 111:
        return "guitar_plucked"
    if 112 <= program <= 119:
        return "drums_percussion"
    return "fx_other"


def infer_library_track_voice(
    track_name: str,
    relative_path: str,
    median_dur_beats: float,
    gm_program: int | None = None,
    is_drum_channel: bool = False,
) -> str:
    """Bestimmt für Library-MIDIs (ohne .txt) sauber die passende der 13 kanonischen Stimmen."""
    if is_drum_channel:
        return "VOICE_DRUMS_PERC"

    tn = (track_name or "").lower()
    rp = relative_path.replace("\\", "/").lower()
    # Zuerst Spurname prüfen (genauer als Ordnername bei Mehrspur-Kits!)
    is_short = median_dur_beats <= 0.42 or bool(
        re.search(r"spic|stac|pizz|marc|short|ostinato|runs?|arp|pluck", tn + " " + rp)
    )

    def _from_text(txt: str) -> str | None:
        if re.search(
            r"\b(hihat|hi-hat|hat|kick|snare|clap|cymbal|crash|tom|taiko|timp|dhol|djun|shaker|rim|perc|drum)\b",
            txt,
        ) and "pitched percussion" not in txt:
            return "VOICE_DRUMS_PERC"
        if re.search(r"pitched percussion|marimba|vibraphone|xylophone|glockenspiel|celesta|bell", txt):
            return "VOICE_KEYS_PIANO"
        if re.search(r"\b(harp|guitar|gitar|lute|banjo|mandolin|pluck)\b", txt):
            return "VOICE_GUITAR_PLUCKED"
        if re.search(r"\b(808|sub\s?bass|bassline|bass\s?loop|synth\s?bass|electric\s?bass|contrabass|double\s?bass)\b", txt):
            return "VOICE_BASS"
        if re.search(r"viol|cello|viola|string|quartet|_st_|_sq_", txt):
            return "VOICE_STRINGS_SHORT" if is_short else "VOICE_STRINGS_LONG"
        if re.search(r"brass|horn|trump|tromp|tromb|tuba|flugel|cornet|cimbas|_br_", txt):
            return "VOICE_BRASS_SHORT" if is_short else "VOICE_BRASS_LONG"
        if re.search(r"woodwind|woods|flute|piccolo|oboe|clarinet|bassoon|basson|english horn|sax|_ww_", txt):
            return "VOICE_WOODWINDS_SHORT" if is_short else "VOICE_WOODWINDS_LONG"
        if re.search(r"choir|chor|vocal|voice|soprano|alto|tenor\s*voice", txt):
            return "VOICE_CHOIR_VOCAL"
        if re.search(r"\bbass\b", txt):
            return "VOICE_BASS"
        if re.search(r"synth|pad|lead|serum|nexus|dx7|arp", txt):
            return "VOICE_SYNTH"
        if re.search(r"piano|keys|grand|rhodes|wurli|organ|harpsichord|clav", txt):
            return "VOICE_KEYS_PIANO"
        return None

    v = _from_text(tn)
    if v:
        return v

    # GM-Programm prüfen (falls explizit gesetzt, d. h. != 0)
    gm_fam = _gm_program_to_family(gm_program)
    if gm_fam == "strings":
        return "VOICE_STRINGS_SHORT" if is_short else "VOICE_STRINGS_LONG"
    if gm_fam == "brass":
        return "VOICE_BRASS_SHORT" if is_short else "VOICE_BRASS_LONG"
    if gm_fam == "woodwinds":
        return "VOICE_WOODWINDS_SHORT" if is_short else "VOICE_WOODWINDS_LONG"
    if gm_fam == "choir_vocal":
        return "VOICE_CHOIR_VOCAL"
    if gm_fam == "guitar_plucked":
        return "VOICE_GUITAR_PLUCKED"
    if gm_fam == "bass":
        return "VOICE_BASS"
    if gm_fam == "synth":
        return "VOICE_SYNTH"
    if gm_fam == "drums_percussion":
        return "VOICE_DRUMS_PERC"

    # Ordner-/Dateiname als Fallback
    v_path = _from_text(rp)
    if v_path:
        return v_path

    if "/runs/" in rp:
        return "VOICE_STRINGS_SHORT"
    return "VOICE_KEYS_PIANO"


def compute_phrase_group_id(relative_midi_path: str) -> str:
    """Bildet eine Gruppen-ID für leak-freien Train/Val-Split.

    Fasst z. B. `cap_st_79_0.mid` .. `cap_st_79_23.mid` oder
    `Hip Hop MIDI 11 - F# Min.mid` & `Hip Hop MIDI 11 - D Min.mid` zur selben Gruppe zusammen!
    """
    p = Path(relative_midi_path.replace("\\", "/"))
    base_stem = _KEY_SUFFIX_GROUP_RE.sub("", p.stem).strip().lower()
    parent_low = p.parent.as_posix().lower()
    raw = f"{parent_low}/{base_stem}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"grp-{digest}"


def compute_music_fingerprints(
    quantized_events: list[tuple[int, str, int, int, bool]],
) -> tuple[str, str]:
    """Berechnet (exact_hash, transposition_invariant_hash).

    `quantized_events`: Liste von (abs_step, voice, pitch, dur_step, is_drum)
    - `exact_hash`: exakt gleiche Noten + Timing + Stimmen
    - `transp_hash`: melodische Tonhöhen relativ zur tiefsten Note verschoben,
      sodass alle 12 Halbton-Transpositionen derselben Phrase denselben Hash erhalten,
      während Dur vs. Moll (unterschiedliche Terz!) verschiedene Hashes behalten!
    """
    if not quantized_events:
        return ("empty", "empty")

    # Sortiert & relativ zum ersten Note-Onset (damit unterschiedliche Vorlauf-Pausen egal sind)
    evs = sorted(quantized_events)
    t0 = evs[0][0]
    melodic_pitches = [e[2] for e in evs if not e[4]]
    min_p = min(melodic_pitches) if melodic_pitches else 0

    exact_parts = []
    transp_parts = []
    for step, voice, pitch, dur, is_drum in evs[:256]:
        dt = step - t0
        exact_parts.append(f"{dt}:{voice}:{pitch}:{dur}")
        rel_p = pitch if is_drum else (pitch - min_p)
        transp_parts.append(f"{dt}:{voice}:{rel_p}:{dur}")

    exact_h = hashlib.sha1("|".join(exact_parts).encode("utf-8")).hexdigest()[:16]
    transp_h = hashlib.sha1("|".join(transp_parts).encode("utf-8")).hexdigest()[:16]
    return exact_h, transp_h


def build_auto_sidecar_meta(
    relative_path: str,
    melodic_notes_pitch_dur: list[tuple[int, float]],
    midi_bpm: float | None,
    is_drum_only: bool,
) -> dict[str, Any]:
    """Erzeugt virtuelle Metadaten im Sidecar-Format für Library-MIDIs ohne `.txt`."""
    genre = infer_genre_from_path(relative_path)
    stem = Path(relative_path).stem

    # Tonart: erst Dateiname/Pfad, dann Krumhansl-Analyse
    if is_drum_only:
        tonart = {"grundton": "-", "modus": "percussion", "sicherheit": "sicher"}
    else:
        key_pair = parse_key_from_text(relative_path)
        if not key_pair:
            key_pair = detect_key_krumhansl(melodic_notes_pitch_dur)
        if key_pair:
            tonart = {"grundton": key_pair[0], "modus": key_pair[1], "sicherheit": "auto"}
        else:
            tonart = {"grundton": "unbekannt", "modus": "unbekannt", "sicherheit": "unsicher"}

    bpm = midi_bpm or parse_bpm_from_text(relative_path)

    return {
        "titel": stem,
        "herkunft": "library",
        "dateityp": "phrase",
        "hauptstil": genre,
        "substil": [],
        "stimmung": [],
        "tonart": tonart,
        "tempo_bpm": round(bpm) if bpm else None,
    }


def median_beats_from_durations(durations_ticks: list[int], ppqn: int) -> float:
    if not durations_ticks or ppqn <= 0:
        return 1.0
    med = statistics.median(durations_ticks)
    return float(med) / float(ppqn)
