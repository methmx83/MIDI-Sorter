"""Multi-Track REMI+ v2 MIDI Tokenizer für Auftakt-AI-MIDI.

Übersetzt mehrspurige DAW-MIDI-Dateien, SymphonyNet-Partituren, gemergte Construction Kits
und MIDI-Sorter `.txt`-Sidecars in eine kompakte, selbstbeschreibende Token-Sequenz:

Verbesserungen in REMI+ v2:
1. Reichhaltige Beschreibungs-Kopfzeile (Conditioning Header):
   `BOS` -> `TYPE_*` (Format/Typ) -> `TIER_*` (Qualitätsstufe) -> `GENRE_*` ->
   optionale `MOOD_*` (nur wenn bekannt!) -> `KEY_*` -> `TEMPO_*` -> `TIMESIG_*` ->
   `HAS_*` (alle aktiven Instrumente im Stück).
2. Sauberes Multi-Channel- & MIDI-Typ-0-Parsing: Noten und `program_change`-Events werden
   strikt pro `(track, channel)` getrennt; Kanal 9 wird immer als `VOICE_DRUMS_PERC` + `DRUM_*`
   kodiert (niemals versehentlich mittransponiert!).
3. Kompaktere Sequenz (~20–25 % mehr Takte im selben Kontext!): `VOICE_*` wird innerhalb
   eines Takts nur bei echtem Stimmenwechsel ausgegeben (an jeder `BAR`-Grenze sauber zurückgesetzt,
   damit taktgenaues Slicing und `detokenize_to_midi` zu 100 % stabil bleiben).
4. Gemeinsamer Kern `tokenize_extracted_notes(...)`, der sowohl einzelne MIDIs als auch
   synchron zusammengeführte Kit-Arrangements (`ml/kit_merger.py`) identisch tokenisiert.
"""

from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido
import yaml

# ---------------------------------------------------------------------------
# 1. Kanonisches Vokabular (REMI+ v2)
# ---------------------------------------------------------------------------

TOKENIZER_VERSION = "remi_plus_v2"

STEPS_PER_BEAT = 12  # 1/4 = 12, 1/8 = 6, 1/16 = 3, 1/8-Triole = 4, 1/16-Triole = 2
MAX_BAR_POS = 71     # Reicht bis 6/4 (72 Schritte: 0..71)
VELOCITY_BINS = 16   # 1..16 (je 8 MIDI-Velocity-Stufen)

# Dauer-Raster in 1/12-Beat-Schritten (1..48 = bis 4 Schläge, danach grobere Sustain-Werte bis 4 Takte)
DURATION_STEPS: list[int] = list(range(1, 49)) + [54, 60, 66, 72, 84, 96, 120, 144, 168, 192]

SPECIAL_TOKENS = ["PAD", "BOS", "EOS", "UNK"]

CANONICAL_TYPES = [
    "TYPE_SYMPHONY",
    "TYPE_KIT_ARRANGEMENT",
    "TYPE_MELODY_LOOP",
    "TYPE_RHYTHM_LOOP",
    "TYPE_INSTRUMENT_PHRASE",
    "TYPE_OWN_SONG",
]

TYPE_LABELS_DE: dict[str, str] = {
    "TYPE_SYMPHONY": "Symphonie / Voll-Partitur",
    "TYPE_KIT_ARRANGEMENT": "Kit-Arrangement (Mehrspur)",
    "TYPE_MELODY_LOOP": "Melodie-Loop",
    "TYPE_RHYTHM_LOOP": "Rhythmus- / Drum-Loop",
    "TYPE_INSTRUMENT_PHRASE": "Instrumenten-Phrase / Solo",
    "TYPE_OWN_SONG": "Eigene Komposition",
}

CANONICAL_TIERS = [
    "TIER_CURATED",
    "TIER_LIBRARY",
]

TIER_LABELS_DE: dict[str, str] = {
    "TIER_CURATED": "Kuratiert / Fokus (Kits, BEST, Eigene, Klassik)",
    "TIER_LIBRARY": "Basis-Library (Gesamtkorpus)",
}

CANONICAL_VOICES = [
    "VOICE_STRINGS_SHORT",
    "VOICE_STRINGS_LONG",
    "VOICE_BRASS_SHORT",
    "VOICE_BRASS_LONG",
    "VOICE_WOODWINDS_SHORT",
    "VOICE_WOODWINDS_LONG",
    "VOICE_CHOIR_VOCAL",
    "VOICE_KEYS_PIANO",
    "VOICE_SYNTH",
    "VOICE_GUITAR_PLUCKED",
    "VOICE_BASS",
    "VOICE_DRUMS_PERC",
    "VOICE_FX_OTHER",
]

CANONICAL_HAS_VOICES = [v.replace("VOICE_", "HAS_", 1) for v in CANONICAL_VOICES]

VOICE_TO_HAS_TOKEN: dict[str, str] = {
    v: v.replace("VOICE_", "HAS_", 1) for v in CANONICAL_VOICES
}

VOICE_LABELS_DE: dict[str, str] = {
    "VOICE_STRINGS_SHORT": "Streicher (Kurz / Spiccato / Staccato)",
    "VOICE_STRINGS_LONG": "Streicher (Lang / Legato / Sustain)",
    "VOICE_BRASS_SHORT": "Blechbläser (Kurz / Staccato / Marcato)",
    "VOICE_BRASS_LONG": "Blechbläser (Lang / Legato / Sustain)",
    "VOICE_WOODWINDS_SHORT": "Holzbläser (Kurz / Staccato)",
    "VOICE_WOODWINDS_LONG": "Holzbläser (Lang / Legato / Sustain)",
    "VOICE_CHOIR_VOCAL": "Chor / Vocal",
    "VOICE_KEYS_PIANO": "Piano / Keys",
    "VOICE_SYNTH": "Synth / Pads / Leads",
    "VOICE_GUITAR_PLUCKED": "Gitarre / Harfe / Zupfinstrumente",
    "VOICE_BASS": "Bass / Sub-Bass",
    "VOICE_DRUMS_PERC": "Drums / Percussion / Pauken",
    "VOICE_FX_OTHER": "FX / Textur",
}

# GM-Programm-Mapping für spätere Rückwandlung (Tokens -> MIDI -> Piano-Roll / SF2)
VOICE_TO_GM_PROGRAM: dict[str, tuple[int, bool]] = {
    "VOICE_STRINGS_SHORT": (45, False),   # Pizzicato / Short Strings
    "VOICE_STRINGS_LONG": (48, False),    # String Ensemble 1
    "VOICE_BRASS_SHORT": (61, False),     # Brass Section
    "VOICE_BRASS_LONG": (60, False),      # French Horn
    "VOICE_WOODWINDS_SHORT": (73, False), # Flute
    "VOICE_WOODWINDS_LONG": (68, False),  # Oboe
    "VOICE_CHOIR_VOCAL": (52, False),     # Choir Aahs
    "VOICE_KEYS_PIANO": (0, False),       # Acoustic Grand Piano
    "VOICE_SYNTH": (81, False),           # Lead 2 (Sawtooth)
    "VOICE_GUITAR_PLUCKED": (25, False),  # Acoustic Guitar (steel)
    "VOICE_BASS": (33, False),            # Electric Bass (finger)
    "VOICE_DRUMS_PERC": (0, True),        # MIDI Channel 10 (index 9)
    "VOICE_FX_OTHER": (99, False),        # FX Atmosphere
}

CANONICAL_GENRES = [
    "GENRE_ORCHESTRAL",
    "GENRE_HYBRID_ORCHESTRAL",
    "GENRE_CINEMATIC",
    "GENRE_CLASSICAL",
    "GENRE_GAME",
    "GENRE_HIP_HOP",
    "GENRE_TRAP",
    "GENRE_POP",
    "GENRE_ROCK_METAL",
    "GENRE_ELECTRONIC",
    "GENRE_RNB_SOUL",
    "GENRE_JAZZ_BIGBAND",
    "GENRE_ACOUSTIC",
    "GENRE_OTHER",
]

CANONICAL_MOODS = [
    "MOOD_DARK",
    "MOOD_EPIC",
    "MOOD_DRAMATIC",
    "MOOD_EMOTIONAL",
    "MOOD_MELANCHOLIC",
    "MOOD_SAD",
    "MOOD_ENERGETIC",
    "MOOD_AGGRESSIVE",
    "MOOD_HEROIC",
    "MOOD_HOPEFUL",
    "MOOD_INSPIRATIONAL",
    "MOOD_TENSE",
    "MOOD_HAUNTING",
    "MOOD_GROOVY",
    "MOOD_LYRICAL",
    "MOOD_DEEP",
    "MOOD_MYSTERIOUS",
    "MOOD_REBELLIOUS",
]

CANONICAL_SECTIONS = [
    "SECTION_INTRO",
    "SECTION_AUFBAU",
    "SECTION_HAUPTTEIL",
    "SECTION_BRIDGE",
    "SECTION_FINALE",
    "SECTION_OUTRO",
]

TONIC_NAMES = ["C", "CS", "D", "DS", "E", "F", "FS", "G", "GS", "A", "AS", "B"]

CANONICAL_KEYS = (
    [f"KEY_{t}_MAJ" for t in TONIC_NAMES]
    + [f"KEY_{t}_MIN" for t in TONIC_NAMES]
    + ["KEY_PERCUSSION", "KEY_UNKNOWN"]
)

TEMPO_BUCKETS = list(range(40, 205, 5))  # 40, 45, ..., 200
CANONICAL_TEMPOS = [f"TEMPO_{b}" for b in TEMPO_BUCKETS] + ["TEMPO_UNKNOWN"]

CANONICAL_TIMESIGS = [
    "TIMESIG_4_4",
    "TIMESIG_3_4",
    "TIMESIG_6_8",
    "TIMESIG_2_4",
    "TIMESIG_5_4",
    "TIMESIG_7_8",
    "TIMESIG_OTHER",
]


def build_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """Erstellt die feste Token <-> ID Tabelle (REMI+ v2)."""
    tokens: list[str] = []
    tokens.extend(SPECIAL_TOKENS)
    tokens.extend(CANONICAL_TYPES)
    tokens.extend(CANONICAL_TIERS)
    tokens.extend(CANONICAL_GENRES)
    tokens.extend(CANONICAL_MOODS)
    tokens.extend(CANONICAL_KEYS)
    tokens.extend(CANONICAL_TEMPOS)
    tokens.extend(CANONICAL_TIMESIGS)
    tokens.extend(CANONICAL_HAS_VOICES)
    tokens.extend(CANONICAL_SECTIONS)
    tokens.append("BAR")
    tokens.extend(f"POS_{i}" for i in range(MAX_BAR_POS + 1))
    tokens.extend(CANONICAL_VOICES)
    tokens.extend(f"PITCH_{p}" for p in range(128))
    tokens.extend(f"DRUM_{p}" for p in range(128))
    tokens.extend(f"VEL_{v}" for v in range(1, VELOCITY_BINS + 1))
    tokens.extend(f"DUR_{d}" for d in DURATION_STEPS)

    token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
    id_to_token = {idx: tok for idx, tok in enumerate(tokens)}
    return token_to_id, id_to_token


TOKEN_TO_ID, ID_TO_TOKEN = build_vocab()
VOCAB_SIZE = len(TOKEN_TO_ID)


# ---------------------------------------------------------------------------
# 2. Normalisierung von Metadaten & Spur-Stimmen
# ---------------------------------------------------------------------------

_NOTE_TO_SEMITONE = {
    "c": 0, "c#": 1, "cis": 1, "db": 1, "des": 1,
    "d": 2, "d#": 3, "dis": 3, "eb": 3, "es": 3,
    "e": 4, "fb": 4, "e#": 5,
    "f": 5, "f#": 6, "fis": 6, "gb": 6, "ges": 6,
    "g": 7, "g#": 8, "gis": 8, "ab": 8, "as": 8,
    "a": 9, "a#": 10, "ais": 10, "bb": 10, "b": 11, "h": 11,
}

_MOOD_SYNONYMS: dict[str, str] = {
    "dark": "MOOD_DARK",
    "düster": "MOOD_DARK",
    "duester": "MOOD_DARK",
    "dunkel": "MOOD_DARK",
    "epic": "MOOD_EPIC",
    "episch": "MOOD_EPIC",
    "dramatic": "MOOD_DRAMATIC",
    "dramatisch": "MOOD_DRAMATIC",
    "emotional": "MOOD_EMOTIONAL",
    "melancholic": "MOOD_MELANCHOLIC",
    "melancholisch": "MOOD_MELANCHOLIC",
    "nachdenklich": "MOOD_MELANCHOLIC",
    "thoughtful": "MOOD_MELANCHOLIC",
    "sad": "MOOD_SAD",
    "traurig": "MOOD_SAD",
    "energetic": "MOOD_ENERGETIC",
    "energetisch": "MOOD_ENERGETIC",
    "high-energy": "MOOD_ENERGETIC",
    "high energy": "MOOD_ENERGETIC",
    "aggressive": "MOOD_AGGRESSIVE",
    "aggressiv": "MOOD_AGGRESSIVE",
    "hard-hitting": "MOOD_AGGRESSIVE",
    "heroic": "MOOD_HEROIC",
    "heroisch": "MOOD_HEROIC",
    "hopeful": "MOOD_HOPEFUL",
    "hoffnungsvoll": "MOOD_HOPEFUL",
    "inspirational": "MOOD_INSPIRATIONAL",
    "inspirierend": "MOOD_INSPIRATIONAL",
    "uplifting": "MOOD_INSPIRATIONAL",
    "tense": "MOOD_TENSE",
    "angespannt": "MOOD_TENSE",
    "spannungsvoll": "MOOD_TENSE",
    "haunting": "MOOD_HAUNTING",
    "unheimlich": "MOOD_HAUNTING",
    "groovy": "MOOD_GROOVY",
    "lyrical": "MOOD_LYRICAL",
    "lyrisch": "MOOD_LYRICAL",
    "deep": "MOOD_DEEP",
    "tiefgründig": "MOOD_DEEP",
    "mysterious": "MOOD_MYSTERIOUS",
    "mysteriös": "MOOD_MYSTERIOUS",
    "geheimnisvoll": "MOOD_MYSTERIOUS",
    "rebellious": "MOOD_REBELLIOUS",
    "rebellisch": "MOOD_REBELLIOUS",
}

SHORT_ARTICULATION_KEYWORDS = (
    "spic", "stac", "pizz", "marc", "hit", "one-shot", "oneshot", "short", "ostinato", "arp", "pluck"
)


def normalize_type_token(raw_type: str | None) -> str:
    val = (raw_type or "").strip().upper()
    if val in TOKEN_TO_ID and val.startswith("TYPE_"):
        return val
    low = val.lower()
    if "own" in low or "full_track" in low or "eigen" in low:
        return "TYPE_OWN_SONG"
    if "kit" in low or "arrangement" in low:
        return "TYPE_KIT_ARRANGEMENT"
    if "rhythm" in low or "drum" in low:
        return "TYPE_RHYTHM_LOOP"
    if "loop" in low or "melod" in low:
        return "TYPE_MELODY_LOOP"
    if "phrase" in low or "solo" in low or "instrument" in low:
        return "TYPE_INSTRUMENT_PHRASE"
    return "TYPE_SYMPHONY"


def normalize_tier_token(raw_tier: str | None) -> str:
    val = (raw_tier or "").strip().upper()
    if val in TOKEN_TO_ID and val.startswith("TIER_"):
        return val
    if "curat" in val.lower() or "best" in val.lower() or "own" in val.lower():
        return "TIER_CURATED"
    return "TIER_LIBRARY"


def normalize_genre_token(genre: str | None, subgenres: list[str] | None = None) -> str:
    raw = (genre or "").strip().lower()
    subs = " ".join(subgenres or []).lower()
    if "hybrid" in raw:
        return "GENRE_HYBRID_ORCHESTRAL"
    if "classic" in raw or "klassik" in raw:
        return "GENRE_CLASSICAL"
    if "game" in raw or "vgm" in raw:
        return "GENRE_GAME"
    if "cinematic" in raw or "trailer" in raw or "film" in raw:
        return "GENRE_HYBRID_ORCHESTRAL" if "hybrid" in subs else "GENRE_CINEMATIC"
    if "orchestr" in raw:
        return "GENRE_HYBRID_ORCHESTRAL" if "hybrid" in subs else "GENRE_ORCHESTRAL"
    if "trap" in raw or "drill" in raw:
        return "GENRE_TRAP"
    if "hip" in raw or "rap" in raw or "boom" in raw:
        return "GENRE_HIP_HOP"
    if "pop" in raw:
        return "GENRE_POP"
    if "metal" in raw or "rock" in raw:
        return "GENRE_ROCK_METAL"
    if "elec" in raw or "edm" in raw or "synth" in raw or "house" in raw or "techno" in raw:
        return "GENRE_ELECTRONIC"
    if "r&b" in raw or "rnb" in raw or "soul" in raw:
        return "GENRE_RNB_SOUL"
    if "jazz" in raw or "bigband" in raw or "big band" in raw or "swing" in raw:
        return "GENRE_JAZZ_BIGBAND"
    if "acoust" in raw or "akust" in raw or "vintage" in raw:
        return "GENRE_ACOUSTIC"
    return "GENRE_OTHER"


def normalize_mood_tokens(moods: list[str] | None, max_moods: int = 3) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for m in moods or []:
        key = str(m).strip().lower()
        tok = _MOOD_SYNONYMS.get(key)
        if not tok:
            for syn, target in _MOOD_SYNONYMS.items():
                if syn in key:
                    tok = target
                    break
        if tok and tok not in seen:
            seen.add(tok)
            result.append(tok)
            if len(result) >= max_moods:
                break
    return result


def normalize_key_token(tonart: dict[str, Any] | None) -> str:
    if not isinstance(tonart, dict):
        return "KEY_UNKNOWN"
    modus = str(tonart.get("modus") or "").strip().lower()
    if modus == "percussion":
        return "KEY_PERCUSSION"
    raw_root = str(tonart.get("grundton") or "").strip().lower()
    raw_root = raw_root.replace("♯", "#").replace("♭", "b")
    semi = _NOTE_TO_SEMITONE.get(raw_root)
    if semi is None:
        return "KEY_UNKNOWN"
    tonic = TONIC_NAMES[semi]
    if modus in ("minor", "moll", "min"):
        return f"KEY_{tonic}_MIN"
    if modus in ("major", "dur", "maj"):
        return f"KEY_{tonic}_MAJ"
    return "KEY_UNKNOWN"


def normalize_tempo_token(bpm: float | int | None) -> str:
    if bpm is None:
        return "TEMPO_UNKNOWN"
    try:
        val = float(bpm)
    except (TypeError, ValueError):
        return "TEMPO_UNKNOWN"
    if not math.isfinite(val) or val <= 0:
        return "TEMPO_UNKNOWN"
    clamped = max(TEMPO_BUCKETS[0], min(TEMPO_BUCKETS[-1], val))
    nearest = min(TEMPO_BUCKETS, key=lambda b: abs(b - clamped))
    return f"TEMPO_{nearest}"


def normalize_timesig_token(ts: str | None) -> str:
    if not ts:
        return "TIMESIG_4_4"
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(ts))
    if not m:
        return "TIMESIG_4_4"
    candidate = f"TIMESIG_{m.group(1)}_{m.group(2)}"
    return candidate if candidate in TOKEN_TO_ID else "TIMESIG_OTHER"


def normalize_section_token(name: str | None) -> str:
    low = (name or "").strip().lower()
    if "intro" in low or "vorlauf" in low:
        return "SECTION_INTRO"
    if "aufbau" in low or "build" in low or "verse" in low or "strophe" in low:
        return "SECTION_AUFBAU"
    if "bridge" in low or "break" in low or "mittel" in low:
        return "SECTION_BRIDGE"
    if "finale" in low or "climax" in low or "chorus" in low or "drop" in low or "refrain" in low:
        return "SECTION_FINALE"
    if "outro" in low or "ende" in low or "end" in low:
        return "SECTION_OUTRO"
    return "SECTION_HAUPTTEIL"


def map_track_to_voice(
    family: str | None,
    articulation: str | None,
    role: str | None,
    track_name: str = "",
    is_drum_channel: bool = False,
) -> str:
    """Ordnet eine MIDI-Spur anhand ihrer Metadaten einer der 13 kanonischen Stimmen zu."""
    if is_drum_channel:
        return "VOICE_DRUMS_PERC"

    fam = (family or "").strip().lower()
    art = (articulation or "").strip().lower()
    rol = (role or "").strip().lower()
    name_low = (track_name or "").strip().lower()

    is_short = any(k in art for k in SHORT_ARTICULATION_KEYWORDS) or any(
        k in name_low for k in ("spic", "stac", "pizz", "marc")
    )

    if fam in ("drums_percussion", "drums", "percussion") or rol in ("percussion", "drums", "rhythmus"):
        return "VOICE_DRUMS_PERC"
    if fam == "bass" or (rol in ("bass", "low-end") and fam not in ("strings", "brass", "keys", "drums_percussion")):
        return "VOICE_BASS"
    if fam in ("strings", "streicher"):
        return "VOICE_STRINGS_SHORT" if is_short else "VOICE_STRINGS_LONG"
    if fam in ("brass", "blechbläser", "blechblaeser"):
        return "VOICE_BRASS_SHORT" if is_short else "VOICE_BRASS_LONG"
    if fam in ("woodwinds", "holzbläser", "holzblaeser"):
        return "VOICE_WOODWINDS_SHORT" if is_short else "VOICE_WOODWINDS_LONG"
    if fam in ("choir_vocal", "choir", "chor", "vocal"):
        return "VOICE_CHOIR_VOCAL"
    if fam in ("guitar_plucked", "guitar", "gitarre"):
        return "VOICE_GUITAR_PLUCKED"
    if fam == "synth":
        return "VOICE_SYNTH"
    if fam in ("keys", "piano", "tasten"):
        return "VOICE_KEYS_PIANO"
    if fam in ("fx_other", "fx") or rol == "fx":
        return "VOICE_FX_OTHER"

    if re.search(r"drum|kick|snare|hat|clap|perc|taiko|timp|dhol|djun|tom|cymb|shaker|rim|piatti|tamb", name_low):
        return "VOICE_DRUMS_PERC"
    if re.search(r"bass|808|sub", name_low):
        return "VOICE_BASS"
    if re.search(r"viol|cello|string|str_|spic|pizz|ark.*hi|ark.*low", name_low):
        return "VOICE_STRINGS_SHORT" if is_short else "VOICE_STRINGS_LONG"
    if re.search(r"brass|horn|trump|tromp|tomp|tromb|tuba|cimbas", name_low):
        return "VOICE_BRASS_SHORT" if is_short else "VOICE_BRASS_LONG"
    if re.search(r"flute|oboe|clar|bassoon|basson|woodwind|ww", name_low):
        return "VOICE_WOODWINDS_SHORT" if is_short else "VOICE_WOODWINDS_LONG"
    if re.search(r"choir|\bchor\b|\bvox\b|voice|vocal|jenny|alto|soprano", name_low):
        return "VOICE_CHOIR_VOCAL"
    if re.search(r"guit|gitar|harp|pluck|banjo", name_low):
        return "VOICE_GUITAR_PLUCKED"
    if re.search(r"synth|pad|lead|nexus|serum|dx7|arp", name_low):
        return "VOICE_SYNTH"
    return "VOICE_KEYS_PIANO"


def quantize_velocity(vel: int) -> int:
    clamped = max(1, min(127, int(vel)))
    return min(VELOCITY_BINS, max(1, math.ceil((clamped / 127.0) * VELOCITY_BINS)))


def quantize_duration(steps_float: float) -> int:
    clamped = max(1.0, float(steps_float))
    return min(DURATION_STEPS, key=lambda d: abs(d - clamped))


def get_token_category(token: str) -> str:
    """Kategorie für farbcodierte Darstellung im Token-Inspektor."""
    if token in SPECIAL_TOKENS:
        return "special"
    if token.startswith(("TYPE_", "TIER_", "GENRE_", "MOOD_", "KEY_", "TEMPO_", "TIMESIG_", "HAS_")):
        return "header"
    if token.startswith(("BAR", "SECTION_")):
        return "structure"
    if token.startswith("POS_"):
        return "time"
    if token.startswith("VOICE_"):
        return "voice"
    if token.startswith("DRUM_"):
        return "drum"
    if token.startswith("PITCH_"):
        return "pitch"
    if token.startswith("VEL_"):
        return "velocity"
    if token.startswith("DUR_"):
        return "duration"
    return "other"


# ---------------------------------------------------------------------------
# 3. MIDI + Sidecar einlesen & in REMI+ v2 Tokens übersetzen
# ---------------------------------------------------------------------------


def load_sidecar_yaml(txt_path: Path | None) -> dict[str, Any]:
    if not txt_path or not txt_path.exists():
        return {}
    raw = txt_path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        parsed = yaml.safe_load(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


@dataclass
class ExtractedNote:
    start_tick: int
    duration_tick: int
    pitch: int
    velocity: int
    voice: str
    is_drum: bool
    track_index: int


@dataclass
class TokenizedSong:
    header_tokens: list[str]
    body_tokens: list[str]
    all_tokens: list[str]
    token_ids: list[int]
    bar_offsets: list[int]  # Index jedes BAR-Tokens in all_tokens
    bar_numbers: list[int]  # 1-basierte Taktnummer je BAR-Token
    total_bars: int
    total_notes: int
    voice_mapping: list[dict[str, Any]]
    bpm: float | None
    time_signature: str
    type_token: str = "TYPE_SYMPHONY"
    tier_token: str = "TIER_LIBRARY"
    active_voices: list[str] | None = None


def _build_bar_grid(
    ppqn: int,
    time_sigs: list[tuple[int, int, int]],
    max_tick: int,
) -> list[tuple[int, int, int, int]]:
    """Erzeugt Taktgrenzen: Liste von (bar_num_1based, start_tick, end_tick, ticks_per_bar)."""
    if not time_sigs:
        time_sigs = [(0, 4, 4)]
    else:
        time_sigs = sorted(time_sigs, key=lambda x: x[0])
        if time_sigs[0][0] > 0:
            time_sigs.insert(0, (0, 4, 4))

    bars: list[tuple[int, int, int, int]] = []
    cur_tick = 0
    bar_num = 1
    ts_idx = 0
    limit = max(max_tick, ppqn * 4)

    while cur_tick <= limit and bar_num <= 4000:
        while ts_idx + 1 < len(time_sigs) and time_sigs[ts_idx + 1][0] <= cur_tick:
            ts_idx += 1
        _, num, den = time_sigs[ts_idx]
        ticks_per_bar = max(1, int(round(ppqn * num * (4.0 / den))))
        next_tick = cur_tick + ticks_per_bar
        if ts_idx + 1 < len(time_sigs) and cur_tick < time_sigs[ts_idx + 1][0] < next_tick:
            next_tick = time_sigs[ts_idx + 1][0]
            ticks_per_bar = max(1, next_tick - cur_tick)
        bars.append((bar_num, cur_tick, next_tick, ticks_per_bar))
        cur_tick = next_tick
        bar_num += 1
        if cur_tick > max_tick:
            break

    return bars


def extract_notes_from_midi(
    midi_path: Path,
    *,
    sidecar_meta: dict[str, Any] | None = None,
    relative_path_hint: str | None = None,
    target_ppqn: int | None = None,
    track_index_offset: int = 0,
    prefer_filename_stem: bool = False,
) -> tuple[
    list[ExtractedNote],
    list[dict[str, Any]],
    list[tuple[int, float]],
    list[tuple[int, int, int]],
    int,
]:
    """Liest alle Noten einer MIDI-Datei sauber kanalgetrennt `(track, channel)` ein.

    Unterstützt optionale PPQN-Normierung (`target_ppqn`) für synchrones Kit-Merging!
    """
    from .library_analyzer import infer_library_track_voice, median_beats_from_durations

    meta = dict(sidecar_meta) if sidecar_meta else {}
    rel_hint = relative_path_hint or midi_path.name

    mf = mido.MidiFile(str(midi_path))
    src_ppqn = max(1, mf.ticks_per_beat)
    out_ppqn = int(target_ppqn) if target_ppqn else src_ppqn
    tick_scale = out_ppqn / float(src_ppqn)

    meta_by_index: dict[int, dict[str, Any]] = {}
    meta_by_name: dict[str, dict[str, Any]] = {}
    for item in meta.get("spuren_metadaten") or []:
        if not isinstance(item, dict):
            continue
        idx = item.get("spur_index")
        if isinstance(idx, int):
            meta_by_index[idx] = item
        sname = str(item.get("spur") or "").strip().lower()
        if sname and sname not in meta_by_name:
            meta_by_name[sname] = item

    tempos: list[tuple[int, float]] = []
    time_sigs: list[tuple[int, int, int]] = []
    notes: list[ExtractedNote] = []
    voice_mapping: list[dict[str, Any]] = []

    for track_idx, track in enumerate(mf.tracks):
        abs_tick = 0
        active_notes: dict[tuple[int, int], list[tuple[int, int, int | None]]] = {}
        current_prog_by_ch: dict[int, int] = {}
        first_prog_by_ch: dict[int, int] = {}
        notes_by_ch: dict[int, list[tuple[int, int, int, int]]] = {}  # ch -> [(start, dur, pitch, vel)]
        track_name = (track.name or "").replace("\x00", "").strip() or f"Spur {track_idx}"

        tmeta = meta_by_index.get(track_idx) or meta_by_name.get(track_name.strip().lower())

        for msg in track:
            abs_tick += msg.time
            if msg.is_meta:
                if msg.type == "set_tempo" and msg.tempo > 0:
                    tempos.append((int(round(abs_tick * tick_scale)), 60_000_000.0 / msg.tempo))
                elif msg.type == "time_signature":
                    time_sigs.append(
                        (int(round(abs_tick * tick_scale)), int(msg.numerator), int(msg.denominator))
                    )
                continue

            ch = getattr(msg, "channel", 0)
            if msg.type == "program_change":
                prog_val = int(msg.program)
                current_prog_by_ch[ch] = prog_val
                if ch not in first_prog_by_ch:
                    first_prog_by_ch[ch] = prog_val
            elif msg.type == "note_on" and msg.velocity > 0:
                active_notes.setdefault((ch, msg.note), []).append(
                    (abs_tick, msg.velocity, current_prog_by_ch.get(ch))
                )
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                stack = active_notes.get((ch, msg.note))
                if stack:
                    start_t, vel, _prog = stack.pop(0)
                    dur_t = max(1, abs_tick - start_t)
                    notes_by_ch.setdefault(ch, []).append((start_t, dur_t, msg.note, vel))

        # Offene Noten am Spur-Ende sauber schließen
        for (ch, pitch), stack in active_notes.items():
            for start_t, vel, _prog in stack:
                dur_t = max(1, abs_tick - start_t)
                notes_by_ch.setdefault(ch, []).append((start_t, dur_t, pitch, vel))

        if not notes_by_ch:
            continue

        # Kanalgetrennt verarbeiten: löst Typ-0-MIDIs & Multi-Channel-Spuren in SymphonyNet sauber auf!
        multi_ch = len(notes_by_ch) > 1
        for ch in sorted(notes_by_ch.keys()):
            ch_notes = notes_by_ch[ch]
            if not ch_notes:
                continue
            is_drum_ch = ch == 9
            ch_prog = first_prog_by_ch.get(ch)
            eff_track_name = f"{track_name} (Ch {ch + 1})" if multi_ch else track_name

            if tmeta and not multi_ch:
                voice = map_track_to_voice(
                    family=tmeta.get("instrumentenfamilie"),
                    articulation=tmeta.get("artikulation"),
                    role=tmeta.get("musikalische_rolle"),
                    track_name=track_name,
                    is_drum_channel=is_drum_ch,
                )
            else:
                med_beats = median_beats_from_durations([d for _, d, _, _ in ch_notes], src_ppqn)
                voice = infer_library_track_voice(
                    track_name=track_name,
                    relative_path=rel_hint,
                    median_dur_beats=med_beats,
                    gm_program=ch_prog,
                    is_drum_channel=is_drum_ch,
                    prefer_filename_stem=prefer_filename_stem and not multi_ch,
                )

            is_drum_voice = voice == "VOICE_DRUMS_PERC"
            voice_mapping.append(
                {
                    "track_index": track_index_offset + track_idx,
                    "channel": ch,
                    "track_name": eff_track_name,
                    "note_count": len(ch_notes),
                    "source_family": (tmeta or {}).get("instrumentenfamilie")
                    or (f"GM {ch_prog}" if ch_prog is not None else "auto-library"),
                    "source_articulation": (tmeta or {}).get("artikulation")
                    or ("auto-short" if voice.endswith("_SHORT") else "auto"),
                    "source_role": (tmeta or {}).get("musikalische_rolle") or "-",
                    "voice_token": voice,
                    "voice_label": VOICE_LABELS_DE.get(voice, voice),
                }
            )

            for start_t, dur_t, pitch, vel in ch_notes:
                s_scaled = int(round(start_t * tick_scale))
                d_scaled = max(1, int(round(dur_t * tick_scale)))
                notes.append(
                    ExtractedNote(
                        start_tick=s_scaled,
                        duration_tick=d_scaled,
                        pitch=pitch,
                        velocity=vel,
                        voice=voice,
                        is_drum=is_drum_voice,
                        track_index=track_index_offset + track_idx,
                    )
                )

    return notes, voice_mapping, tempos, time_sigs, out_ppqn


def tokenize_extracted_notes(
    *,
    notes: list[ExtractedNote],
    voice_mapping: list[dict[str, Any]],
    tempos: list[tuple[int, float]],
    time_sigs: list[tuple[int, int, int]],
    ppqn: int,
    relative_path_hint: str,
    sidecar_meta: dict[str, Any] | None = None,
    is_merged_kit: bool = False,
) -> TokenizedSong:
    """Gemeinsamer REMI+ v2 Encoder für einzelne MIDIs und gemergte Multi-Stem-Kits."""
    from .library_analyzer import build_auto_sidecar_meta, infer_tier_from_path, infer_type_from_path

    has_sidecar = bool(sidecar_meta)
    meta = dict(sidecar_meta) if sidecar_meta else {}
    ticks_per_step = ppqn / float(STEPS_PER_BEAT)

    midi_first_bpm: float | None = None
    if tempos:
        tempos = sorted(tempos, key=lambda x: x[0])
        midi_first_bpm = tempos[0][1]

    # Vorab Taktanzahl schätzen für Typ-Erkennung
    approx_bars = 0
    if notes:
        max_tick_pre = max(n.start_tick + n.duration_tick for n in notes)
        bars_pre = _build_bar_grid(ppqn, time_sigs, max_tick_pre)
        approx_bars = len(bars_pre)
    else:
        bars_pre = []

    active_tracks_cnt = len(voice_mapping)
    if not has_sidecar:
        melodic_pd = [(n.pitch, n.duration_tick / float(ppqn)) for n in notes if not n.is_drum]
        is_drum_only = len(notes) > 0 and len(melodic_pd) == 0
        meta = build_auto_sidecar_meta(
            relative_path_hint,
            melodic_pd,
            midi_first_bpm,
            is_drum_only,
            is_merged_kit=is_merged_kit,
            active_tracks=active_tracks_cnt,
            total_bars=approx_bars,
        )

    primary_bpm: float | None = None
    if isinstance(meta.get("tempo_bpm"), (int, float)):
        primary_bpm = float(meta["tempo_bpm"])
    elif midi_first_bpm is not None:
        primary_bpm = midi_first_bpm

    if time_sigs:
        time_sigs = sorted(time_sigs, key=lambda x: x[0])
        primary_ts = f"{time_sigs[0][1]}/{time_sigs[0][2]}"
    else:
        primary_ts = str(meta.get("taktart") or "4/4").split(" ")[0]

    # Typ & Qualitäts-Stufe bestimmen
    raw_type = meta.get("dateityp")
    if has_sidecar:
        type_tok = normalize_type_token(
            "TYPE_OWN_SONG" if str(meta.get("herkunft") or "").lower() != "library" else raw_type
        )
        tier_tok = "TIER_CURATED"
    else:
        type_tok = normalize_type_token(
            raw_type
            or infer_type_from_path(
                relative_path_hint,
                has_sidecar=False,
                is_merged_kit=is_merged_kit,
                active_tracks=active_tracks_cnt,
                total_bars=approx_bars,
            )
        )
        tier_tok = normalize_tier_token(
            meta.get("tier")
            or infer_tier_from_path(
                relative_path_hint,
                has_sidecar=False,
                is_merged_kit=is_merged_kit,
            )
        )

    # Aktive Stimmen im Stück (in fester kanonischer Reihenfolge -> HAS_*-Tokens!)
    present_voice_set = {n.voice for n in notes if n.voice in VOICE_TO_HAS_TOKEN}
    active_voices_sorted = [v for v in CANONICAL_VOICES if v in present_voice_set]
    has_voice_tokens = [VOICE_TO_HAS_TOKEN[v] for v in active_voices_sorted]

    # Conditioning-Kopfzeile (REMI+ v2)
    header_tokens: list[str] = [
        "BOS",
        type_tok,
        tier_tok,
        normalize_genre_token(meta.get("hauptstil"), meta.get("substil")),
    ]
    header_tokens.extend(normalize_mood_tokens(meta.get("stimmung")))
    header_tokens.append(normalize_key_token(meta.get("tonart")))
    header_tokens.append(normalize_tempo_token(primary_bpm))
    header_tokens.append(normalize_timesig_token(primary_ts))
    header_tokens.extend(has_voice_tokens)

    if not notes:
        all_tokens = header_tokens + ["EOS"]
        return TokenizedSong(
            header_tokens=header_tokens,
            body_tokens=["EOS"],
            all_tokens=all_tokens,
            token_ids=[TOKEN_TO_ID.get(t, TOKEN_TO_ID["UNK"]) for t in all_tokens],
            bar_offsets=[],
            bar_numbers=[],
            total_bars=0,
            total_notes=0,
            voice_mapping=voice_mapping,
            bpm=primary_bpm,
            time_signature=primary_ts,
            type_token=type_tok,
            tier_token=tier_tok,
            active_voices=active_voices_sorted,
        )

    bars = bars_pre
    section_starts: dict[int, str] = {}
    for sec in meta.get("abschnitte") or []:
        if isinstance(sec, dict) and isinstance(sec.get("von_takt"), int):
            section_starts[sec["von_takt"]] = normalize_section_token(sec.get("name"))

    notes_by_bar: dict[int, list[tuple[int, int, int, int, str, bool, int]]] = {}
    bar_starts = [b[1] for b in bars]

    for n in notes:
        b_idx = bisect.bisect_right(bar_starts, n.start_tick) - 1
        b_idx = max(0, min(len(bars) - 1, b_idx))
        bar_num, b_start, _b_end, _b_len = bars[b_idx]
        pos_steps = int(round((n.start_tick - b_start) / ticks_per_step))
        pos_steps = max(0, min(MAX_BAR_POS, pos_steps))
        dur_steps = quantize_duration(n.duration_tick / ticks_per_step)
        vel_bin = quantize_velocity(n.velocity)
        voice_order = CANONICAL_VOICES.index(n.voice) if n.voice in CANONICAL_VOICES else 99
        notes_by_bar.setdefault(bar_num, []).append(
            (pos_steps, voice_order, n.pitch, vel_bin, n.voice, n.is_drum, dur_steps)
        )

    active_bar_nums = sorted(notes_by_bar.keys())
    first_active_bar = active_bar_nums[0]
    last_active_bar = active_bar_nums[-1]

    body_tokens: list[str] = []
    bar_offsets: list[int] = []
    bar_numbers: list[int] = []
    header_len = len(header_tokens)

    for bar_num, _b_start, _b_end, _b_len in bars:
        if bar_num < first_active_bar or bar_num > last_active_bar:
            continue

        if bar_num in section_starts:
            body_tokens.append(section_starts[bar_num])

        bar_offsets.append(header_len + len(body_tokens))
        bar_numbers.append(bar_num)
        body_tokens.append("BAR")

        bar_events = notes_by_bar.get(bar_num)
        if not bar_events:
            continue

        # Deterministische Reihenfolge innerhalb jedes Takts:
        # Position -> Stimme -> Tonhöhe -> höchste Velocity -> längste Dauer
        bar_events.sort(key=lambda e: (e[0], e[1], e[2], -e[3], -e[6]))

        last_pos = -1
        last_voice = ""  # Nur am Takt-Anfang zurücksetzen (spart ~20-25 % Tokens bei Solo/Phrasen!)
        seen_at_pos: set[tuple[int, str, int]] = set()

        for ev in bar_events:
            pos_steps, _v_ord, pitch, vel_bin, voice, is_drum, dur_steps = ev
            dedup_key = (pos_steps, voice, pitch)
            if dedup_key in seen_at_pos:
                continue
            seen_at_pos.add(dedup_key)

            if pos_steps != last_pos:
                body_tokens.append(f"POS_{pos_steps}")
                last_pos = pos_steps

            if voice != last_voice:
                body_tokens.append(voice)
                last_voice = voice

            pitch_tok = f"DRUM_{pitch}" if is_drum else f"PITCH_{pitch}"
            body_tokens.append(pitch_tok)
            body_tokens.append(f"VEL_{vel_bin}")
            body_tokens.append(f"DUR_{dur_steps}")

    body_tokens.append("EOS")
    all_tokens = header_tokens + body_tokens
    token_ids = [TOKEN_TO_ID.get(t, TOKEN_TO_ID["UNK"]) for t in all_tokens]

    return TokenizedSong(
        header_tokens=header_tokens,
        body_tokens=body_tokens,
        all_tokens=all_tokens,
        token_ids=token_ids,
        bar_offsets=bar_offsets,
        bar_numbers=bar_numbers,
        total_bars=len(bar_offsets),
        total_notes=len(notes),
        voice_mapping=voice_mapping,
        bpm=primary_bpm,
        time_signature=primary_ts,
        type_token=type_tok,
        tier_token=tier_tok,
        active_voices=active_voices_sorted,
    )


def tokenize_midi_file(
    midi_path: Path,
    sidecar_meta: dict[str, Any] | None = None,
    relative_path_hint: str | None = None,
) -> TokenizedSong:
    """Liest eine MIDI-Datei + optionale Sidecar-Metadaten ein und erzeugt REMI+ v2 Tokens."""
    rel_hint = relative_path_hint or midi_path.name
    notes, voice_mapping, tempos, time_sigs, ppqn = extract_notes_from_midi(
        midi_path,
        sidecar_meta=sidecar_meta,
        relative_path_hint=rel_hint,
    )
    return tokenize_extracted_notes(
        notes=notes,
        voice_mapping=voice_mapping,
        tempos=tempos,
        time_sigs=time_sigs,
        ppqn=ppqn,
        relative_path_hint=rel_hint,
        sidecar_meta=sidecar_meta,
        is_merged_kit=False,
    )


# ---------------------------------------------------------------------------
# 4. Rückwandlung: Tokens -> MIDI (kompatibel mit REMI+ v1 UND v2!)
# ---------------------------------------------------------------------------


def detokenize_to_midi(tokens: list[str], ppqn: int = 480) -> mido.MidiFile:
    """Wandelt eine REMI+ v1/v2 Token-Sequenz zurück in eine abspielbare Mehrspur-MIDI-Datei."""
    mf = mido.MidiFile(ticks_per_beat=ppqn)
    ticks_per_step = ppqn / float(STEPS_PER_BEAT)

    bpm = 120.0
    ts_num, ts_den = 4, 4
    for tok in tokens[:40]:
        if tok == "BAR":
            break
        if tok.startswith("TEMPO_") and tok != "TEMPO_UNKNOWN":
            try:
                bpm = float(tok.split("_", 1)[1])
            except ValueError:
                pass
        elif tok.startswith("TIMESIG_") and tok != "TIMESIG_OTHER":
            parts = tok.split("_")
            if len(parts) == 3:
                try:
                    ts_num, ts_den = int(parts[1]), int(parts[2])
                except ValueError:
                    pass

    ticks_per_bar = int(round(ppqn * ts_num * (4.0 / ts_den)))

    meta_track = mido.MidiTrack()
    meta_track.name = "Tempo & TimeSig"
    meta_track.append(mido.MetaMessage("set_tempo", tempo=int(round(60_000_000.0 / bpm)), time=0))
    meta_track.append(mido.MetaMessage("time_signature", numerator=ts_num, denominator=ts_den, time=0))
    mf.tracks.append(meta_track)

    voice_events: dict[str, list[tuple[int, int, int, int]]] = {}

    bar_idx = -1
    cur_pos = 0
    cur_voice = "VOICE_KEYS_PIANO"

    i = 0
    n_tok = len(tokens)
    while i < n_tok:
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
            if bar_idx < 0:
                bar_idx = 0
            try:
                pitch = int(tok.split("_", 1)[1])
            except ValueError:
                i += 1
                continue
            vel_bin = 10
            dur_steps = 6
            if i + 1 < n_tok and tokens[i + 1].startswith("VEL_"):
                try:
                    vel_bin = int(tokens[i + 1].split("_", 1)[1])
                except ValueError:
                    pass
                i += 1
            if i + 1 < n_tok and tokens[i + 1].startswith("DUR_"):
                try:
                    dur_steps = int(tokens[i + 1].split("_", 1)[1])
                except ValueError:
                    pass
                i += 1

            start_tick = bar_idx * ticks_per_bar + int(round(cur_pos * ticks_per_step))
            dur_tick = max(1, int(round(dur_steps * ticks_per_step)))
            vel_midi = max(1, min(127, int(round((vel_bin / float(VELOCITY_BINS)) * 127))))
            voice_key = "VOICE_DRUMS_PERC" if tok.startswith("DRUM_") else cur_voice

            ev_list = voice_events.setdefault(voice_key, [])
            ev_list.append((start_tick, 1, pitch, vel_midi))
            ev_list.append((start_tick + dur_tick, 0, pitch, 0))
        i += 1

    melodic_channel = 0
    for voice in CANONICAL_VOICES:
        ev_list = voice_events.get(voice)
        if not ev_list:
            continue
        prog, is_drum = VOICE_TO_GM_PROGRAM.get(voice, (0, False))
        if is_drum:
            ch = 9
        else:
            ch = melodic_channel
            melodic_channel = (melodic_channel + 1) % 16
            if melodic_channel == 9:
                melodic_channel = 10

        tr = mido.MidiTrack()
        tr.name = VOICE_LABELS_DE.get(voice, voice)
        if not is_drum:
            tr.append(mido.Message("program_change", program=prog, channel=ch, time=0))

        ev_list.sort(key=lambda x: (x[0], x[1], x[2]))
        last_tick = 0
        for abs_t, is_on, pitch, vel in ev_list:
            delta = max(0, abs_t - last_tick)
            last_tick = abs_t
            if is_on:
                tr.append(mido.Message("note_on", note=pitch, velocity=vel, channel=ch, time=delta))
            else:
                tr.append(mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=delta))
        mf.tracks.append(tr)

    return mf
