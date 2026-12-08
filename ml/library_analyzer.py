"""Automatische Metadaten-Erkennung, Ordner-Tagging & Transpositions-Deduplizierung für Library-MIDIs.

Nutzt die reale Ordner- & Dateinamenstruktur (z. B. SymphonyNet, Orchestral/Instruments,
Melodie-Loops, Construction Kits) sowie GM-Programme und Notendauern für vollautomatische
und präzise Beschreibungs-Tokens (`TYPE_*`, `TIER_*`, `GENRE_*`, `MOOD_*`, `KEY_*`, `TEMPO_*`, `VOICE_*`):
1. Saubere Genre-, Format-/Typ-, Qualitätsstufen- & Mood-Erkennung über alle Pfad-Ebenen
2. Präzise Stimmen-Zuordnung (`VOICE_*`) mit korrektem GM-Mapping (inkl. Timpani/Harp/Pizzicato)
   und kanalgetrennter Auswertung (Kanal 9 = immer Drums)
3. Tonart-Erkennung aus Dateinamen/Pfad mit Krumhansl-Schmuckler-Fallback
4. Tempo-Erkennung aus MIDI-Events oder Dateinamen/Pfad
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

# Nur echte System-/Archiv-Ordner überspringen (NICHT musikalische Kit-Ordner wie "_A_New_Hope_(Key_F_Minor)"!)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        "_archive",
        "_archiv",
        "_backup",
        "_backups",
        "_trash",
        "_discard",
        "_aussortiert",
        "_tmp",
        "_temp",
        ".git",
        ".vscode",
    }
)


def should_skip_directory(dirname: str) -> bool:
    low = dirname.strip().lower()
    if not low or low.startswith("."):
        return True
    return low in SKIP_DIR_NAMES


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

# Erkennt z. B. "D# Min", "C_Minor", "D-minor", "Amin", "F#m", "A Maj", "_Dm ", "Fm/", "(Key_F_Minor)"
# Hinweis: `/` und schmale Unicode-Leerzeichen (\s) zählen ebenfalls als saubere Trenner am Ordnerende!
_FILENAME_KEY_EXPLICIT_RE = re.compile(
    r"(?:^|[\s_\-\(/]|key[_\s-])([A-Ga-g][#b]?)\s*[_\-]?\s*(minor|major|min|maj|moll|dur)(?=$|[\s_\-\)\./])",
    re.IGNORECASE,
)
_FILENAME_KEY_SHORT_M_RE = re.compile(
    r"(?:^|[\s_\-\(/]|key[_\s-])([A-Ga-g][#b]?)m(?=$|[\s_\-\)\./])",
    re.IGNORECASE,
)
# Erkennt blanke Dur-Tonarten direkt nach BPM-Angabe (z. B. "05 - 110 bpm - D", "07 - 99 bpm F#", "09_108_bpm_B")
_FILENAME_KEY_AFTER_BPM_RE = re.compile(
    r"\b\d{2,3}\s*[_\-]?\s*bpm\s*[_\-\s]+\s*([A-G][#b]?)(?=$|[\s_\-\)\./])",
    re.IGNORECASE,
)

# Erkennt z. B. "144 BPM", "90BPM", "70Bpm", "87_BPM", "120BPMDemo", "Bpm90", "BPM_75",
# "_160_C_Minor", "_138_C#m_", "08 087 Dmin", "_D#m_115.mid", "- 145 E Min"
_FILENAME_BPM_RE = re.compile(
    r"(?:(?:^|[\s_\-\(/])(\d{2,3})\s*[_\-]?\s*bpm(?:demo)?(?=$|[\s_\-\)\./])"
    r"|(?:^|[\s_\-\(/])bpm\s*[_\-]?\s*(\d{2,3})(?=$|[\s_\-\)\./]))",
    re.IGNORECASE,
)
_FILENAME_TEMPO_NUM_RE = re.compile(
    r"(?:(?:^|[\s_\-\(/])(\d{2,3})_[A-Ga-g][#b]?_?(?:Min|Maj|Minor|Major|m)(?=$|[\s_\-\)\./])"
    r"|(?:^|[\s_\-\(/])(0?[5-9]\d|1\d\d|2[01]\d)\s+[A-Ga-g][#b]?\s*[_\-]?\s*(?:Min|Maj|Minor|Major|m)(?=$|[\s_\-\)\./])"
    r"|_[A-Ga-g][#b]?(?:min|maj|m)?_(\d{2,3})(?=$|[\s_\-\)\./])"
    r"|-\s*(\d{2,3})\s+[A-Ga-g][#b]?\s*(?:Min|Maj|Minor|Major)\b)",
    re.IGNORECASE,
)
_KEY_SUFFIX_GROUP_RE = re.compile(
    r"(?:[_-]\d{1,2}|\s*-\s*[A-Ga-g][#b]?\s*(?:min|maj|minor|major))$",
    re.IGNORECASE,
)
_GENERIC_TRACK_NAME_RE = re.compile(
    r"^(?:spur\s*\d+|track\s*\d*|midi\s*(?:out\s*#?)?\d*|channel\s*\d*|ch\s*\d*|untitled|new\s*track|inst(?:rument)?\s*\d*|seq\s*\d*)$",
    re.IGNORECASE,
)


def _has_word(text: str, pattern: str) -> bool:
    return bool(re.search(rf"(?:^|[\s_\-\(/])(?:{pattern})(?=$|[\s_\-\)\./])", text, re.IGNORECASE))


def infer_genre_from_path(relative_path: str) -> str:
    """Leitet das echte Genre sauber aus allen Pfad-Ebenen ab (ohne blindes Orchestral-Fallback!)."""
    low = relative_path.replace("\\", "/").lower()
    parts = [p for p in low.split("/") if p]
    folder_parts = parts[:-1] if len(parts) > 1 else parts
    folder_path = "/".join(folder_parts)
    # Kategorie-Ordner (obere 2 Ebenen) getrennt von einzelnen Song-/Kit-Titeln auswerten,
    # damit z. B. "Rockstar" oder "Rock_It" in Kits/Mixed nicht fälschlich als Metal gelten!
    cat_path = "/".join(folder_parts[:2]) if folder_parts else low
    song_folder = "/".join(folder_parts[2:]) if len(folder_parts) > 2 else ""

    # 1. Sehr spezifische Stil-Ordner zuerst
    if "classical" in folder_path or "icking-archive" in low:
        return "Classical"
    if "game_themes" in folder_path or "game theme" in folder_path or "/game/" in f"/{folder_path}/":
        return "Game"
    if _has_word(cat_path, r"hybrid"):
        return "Hybrid Orchestral"
    if "cinematic" in folder_path or "trailer" in folder_path:
        return "Cinematic"
    # Unterordner wie "Hip Hop-1" innerhalb eines Sammel-Kit-Ordners Vorrang vor "trap" geben
    if song_folder and _has_word(song_folder, r"hiphop|hip[\s_\-]?hop|boom[\s_\-]?bap"):
        return "Hip-Hop"
    if "trap" in cat_path or "drill" in cat_path or _has_word(folder_path, r"trap|drill"):
        return "Trap"
    if any(k in cat_path for k in ("hiphop", "hip-hop", "hip_hop", "hip hop", "boom")) or _has_word(
        folder_path, r"hiphop|hip[\s_\-]?hop|boom[\s_\-]?bap"
    ):
        return "Hip-Hop"
    if any(k in cat_path for k in ("rnb", "r&b", "soul")) or _has_word(folder_path, r"rnb|r&b|soul"):
        return "RnB"
    if any(k in cat_path for k in ("synth", "edm", "electronic", "house", "techno", "cyber")) or _has_word(
        folder_path, r"synth|edm|electronic|techno|cyber"
    ):
        return "Electronic"
    if _has_word(folder_path, r"pop|pop[\s_\-]?rock"):
        return "Pop"
    # Metal/Rock NUR auf echten Kategorie-Ordnern (nicht auf Songtiteln wie "Rockstar" / "Rock_It" / "Metals")
    if _has_word(cat_path, r"metal|rock"):
        return "Metal"
    if _has_word(folder_path, r"jazz|jazzy|bigband|big[\s_\-]?band"):
        return "Jazz"

    # 2. Explizite Orchester-/Kammermusik-Bereiche (inkl. SymphonyNet & Piano and Strings)
    if any(
        k in folder_path
        for k in (
            "orchestr",
            "symphon",
            "piano and strings",
            "quartet",
            "emotional piano",
            "piano-violin",
        )
    ):
        return "Orchestral"

    # 3. Melodie-Loops / Kits / reine Drums ohne klares Subgenre -> nicht blind Orchestral stempeln!
    if "vintage" in folder_path or "acoustic" in folder_path:
        return "Acoustic"
    if "melodie-loops" in folder_path or "kits" in folder_path or "drums" in cat_path:
        return "Other"

    return "Other"


def infer_type_from_path(
    relative_path: str,
    *,
    has_sidecar: bool = False,
    is_merged_kit: bool = False,
    active_tracks: int = 1,
    total_bars: int = 0,
) -> str:
    """Bestimmt den musikalischen Dateityp (`TYPE_*`) für klare Struktur-Trennung im Modell."""
    low = relative_path.replace("\\", "/").lower()
    padded = f"/{low}"
    if has_sidecar or "own-compositions" in low:
        return "TYPE_OWN_SONG"
    # Reine Drum-/Percussion-Ordner VOR melodie-loops & Kits prüfen (z. B. DRUMS/Drumkits/Consolidated_Kit)
    if (
        "/drums/" in padded
        or "/drumkits/" in padded
        or "drum loop" in low
        or "drum-loop" in low
        or "perc-loop" in low
        or "percussion loop" in low
        or "/hihats/" in padded
    ):
        return "TYPE_RHYTHM_LOOP"
    if is_merged_kit:
        return "TYPE_KIT_ARRANGEMENT"
    if re.search(r"/(?:kits(?:[-_\s]*\d+)?|[\w-]+[-_]kits)/", padded):
        if (
            "all_track" in low
            or "all_midi" in low
            or "full_mix" in low
            or "full mix" in low
            or active_tracks >= 3
        ):
            return "TYPE_KIT_ARRANGEMENT"
        return "TYPE_INSTRUMENT_PHRASE"
    if "rhythm" in low:
        return "TYPE_RHYTHM_LOOP"
    if "melodie-loops" in low or "melody-loops" in low or "melody_loops" in low:
        return "TYPE_MELODY_LOOP"
    if "orchestral/contemporary" in low or "orchestral/classical" in low:
        return "TYPE_SYMPHONY"
    if "orchestral/instruments" in low:
        # Größere Mehrspur-Stücke (z. B. game_themes / komplette Quartette) vs. kurze Instrumenten-Phrasen
        if active_tracks >= 4 and total_bars >= 24:
            return "TYPE_SYMPHONY"
        return "TYPE_INSTRUMENT_PHRASE"

    if active_tracks >= 4 and total_bars >= 24:
        return "TYPE_SYMPHONY"
    if total_bars <= 16 and active_tracks <= 2:
        return "TYPE_MELODY_LOOP"
    return "TYPE_SYMPHONY"


def infer_tier_from_path(
    relative_path: str,
    *,
    has_sidecar: bool = False,
    is_merged_kit: bool = False,
) -> str:
    """Unterscheidet handverlesene/hochwertige Referenz-Quellen (`TIER_CURATED`) vom großen Basis-Korpus."""
    low = relative_path.replace("\\", "/").lower()
    if has_sidecar or is_merged_kit:
        return "TIER_CURATED"
    if any(
        marker in f"/{low}/"
        for marker in (
            "/best/",
            "/emotional piano/",
            "/game_themes/",
            "/classical/",
            "/piano and strings/",
            "/own-compositions/",
        )
    ):
        return "TIER_CURATED"
    if any(k in low for k in ("all_track", "all_midi", "consolidated_kit")):
        return "TIER_CURATED"
    return "TIER_LIBRARY"


def infer_moods_from_path(relative_path: str) -> list[str]:
    """Leitet Stimmungen NUR ab, wenn der Ordner-/Kitname eindeutig eine Stimmung trägt (sonst leer!)."""
    low = relative_path.replace("\\", "/").lower()
    moods: list[str] = []

    def _add(m: str) -> None:
        if m not in moods and len(moods) < 3:
            moods.append(m)

    if _has_word(low, r"mystery|mysterious|mystical"):
        _add("Mysterious")
    if _has_word(low, r"emotional"):
        _add("Emotional")
    if _has_word(low, r"battle|war"):
        _add("Epic")
        _add("Dramatic")
    elif _has_word(low, r"epic|cinematic|trailer"):
        _add("Epic")
    if _has_word(low, r"dark|eclipse|ruination|deception|ghostly"):
        _add("Dark")
    if _has_word(low, r"haunting|horror|creepy|scary"):
        _add("Haunting")
    if _has_word(low, r"sad|sadness|melanchol\w*|nostalgic|nostalgia|forgot[\s_\-]?you|distant"):
        _add("Melancholic")
    if _has_word(low, r"drama|dramatic|tense|tension|security\s+risk"):
        _add("Dramatic")
    if _has_word(low, r"inspiring|inspirational|uplifting"):
        _add("Inspirational")
    if _has_word(low, r"heroic|heroes"):
        _add("Heroic")
    if _has_word(low, r"hope|hopeful|cheerful|victory|glory|celestial"):
        _add("Hopeful")
    return moods


def _parse_key_single(text: str) -> tuple[str, str] | None:
    # 1. Vollständige Modus-Angaben zuerst ("D-minor", "C# Min", "G Major", "F#min")
    m = _FILENAME_KEY_EXPLICIT_RE.search(text)
    if m:
        raw_root = m.group(1).lower()
        raw_mode = m.group(2).lower()
        semi = _KEY_ROOT_MAP.get(raw_root)
        if semi is not None:
            tonic_display = TONIC_NAMES[semi].replace("S", "#")
            mode = "minor" if raw_mode in ("minor", "min", "moll") else "major"
            return tonic_display, mode

    # 2. Kurzform wie "Am", "F#m", "D#m", "Ebm" (engl. "I am ..." ausklammern!)
    for m2 in _FILENAME_KEY_SHORT_M_RE.finditer(text):
        raw_root = m2.group(1).lower()
        if raw_root == "a":
            prefix = text[max(0, m2.start() - 3) : m2.start() + 1].lower()
            if re.search(r"\bi\s+$", prefix):
                continue
        semi = _KEY_ROOT_MAP.get(raw_root)
        if semi is not None:
            tonic_display = TONIC_NAMES[semi].replace("S", "#")
            return tonic_display, "minor"

    # 3. Blanke Dur-Tonart direkt nach BPM-Angabe (z. B. "05 - 110 bpm - D", "07 - 99 bpm F#")
    m3 = _FILENAME_KEY_AFTER_BPM_RE.search(text)
    if m3:
        raw_root = m3.group(1).lower()
        semi = _KEY_ROOT_MAP.get(raw_root)
        if semi is not None:
            tonic_display = TONIC_NAMES[semi].replace("S", "#")
            return tonic_display, "major"

    return None


def parse_key_from_text(text: str) -> tuple[str, str] | None:
    """Sucht eine explizite Tonart zuerst im Dateinamen, dann im Ordnerpfad."""
    norm = text.replace("\\", "/")
    if "/" in norm:
        folder_part, file_part = norm.rsplit("/", 1)
        res = _parse_key_single(file_part)
        if res:
            return res
        return _parse_key_single(folder_part)
    return _parse_key_single(norm)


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


def _parse_bpm_single(text: str) -> float | None:
    m = _FILENAME_BPM_RE.search(text)
    if m:
        raw = m.group(1) or m.group(2)
        if raw:
            val = int(raw)
            if 40 <= val <= 220:
                return float(val)
    m2 = _FILENAME_TEMPO_NUM_RE.search(text)
    if m2:
        raw = m2.group(1) or m2.group(2) or m2.group(3) or m2.group(4)
        if raw:
            val = int(raw)
            if 40 <= val <= 220:
                return float(val)
    return None


def parse_bpm_from_text(text: str) -> float | None:
    """Sucht eine BPM-Angabe zuerst im Dateinamen, dann im Ordnerpfad (inkl. Drumkits wie '... - 140')."""
    norm = text.replace("\\", "/")
    if "/" in norm:
        folder_part, file_part = norm.rsplit("/", 1)
        res = _parse_bpm_single(file_part)
        if res is not None:
            return res
        res_dir = _parse_bpm_single(folder_part)
        if res_dir is not None:
            return res_dir
    else:
        res = _parse_bpm_single(norm)
        if res is not None:
            return res

    # Spezialfall Drumkits / Consolidated_Kit (z. B. "Kit 01 - Shots - 140/Consolidated_Kit_01_Shots_140.mid")
    if "drumkit" in norm.lower() or "consolidated_kit" in norm.lower():
        m_dk = re.search(r"(?:-\s*|_)(\d{2,3})(?=\.mid|/|$)", norm, re.IGNORECASE)
        if m_dk:
            val = int(m_dk.group(1))
            if 60 <= val <= 200:
                return float(val)
    return None


def _gm_program_to_family(program: int | None) -> tuple[str | None, bool]:
    """Ordnet ein explizites GM-Programm (> 0) einer Instrumentenfamilie + force_short zu.

    Korrigiert insbesondere Orchestral Harp (46 -> guitar_plucked), Timpani (47 -> drums_percussion)
    und Pizzicato Strings (45 -> strings + short).
    """
    if program is None or program <= 0:
        return None, False
    if 1 <= program <= 23:
        return "keys", False
    if 24 <= program <= 31:
        return "guitar_plucked", False
    if 32 <= program <= 39:
        return "bass", False
    if program == 45:  # Pizzicato Strings
        return "strings", True
    if program == 46:  # Orchestral Harp
        return "guitar_plucked", False
    if program == 47:  # Timpani
        return "drums_percussion", True
    if 40 <= program <= 51:
        return "strings", False
    if 52 <= program <= 55:
        return "choir_vocal", False
    if 56 <= program <= 63:
        return "brass", False
    if 64 <= program <= 79:
        return "woodwinds", False
    if 80 <= program <= 103:
        return "synth", False
    if 104 <= program <= 111:
        return "guitar_plucked", False
    if 112 <= program <= 119:
        return "drums_percussion", True
    return "fx_other", False


def _tokenize_voice_text(raw: str) -> tuple[str, set[str]]:
    """Normalisiert Spur-/Dateinamen inkl. CamelCase-Trennung (z. B. FullStr -> full str, HatClsd -> hat clsd)."""
    if not raw:
        return "", set()
    s = re.sub(r"([a-zäöüß])([A-ZÄÖÜ])", r"\1 \2", raw)
    s = re.sub(r"([A-ZÄÖÜ]+)([A-ZÄÖÜ][a-zäöüß])", r"\1 \2", s)
    s = s.lower()
    s = re.sub(r"[/\\_,.;:()\[\]{}+\-]+", " ", s)
    # Nachgestellte Ziffern trennen außer bei geschützten Kürzeln (808, dx7, 8va, d2)
    s = re.sub(r"\b(?!808\b|dx7\b|8va\b|d2\b)([a-zäöüß]+)(\d+)\b", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s, set(s.split(" ")) if s else set()


def _match_voice_from_text(txt: str, is_short: bool) -> str | None:
    norm, toks = _tokenize_voice_text(txt)
    if not norm:
        return None

    has_any = lambda *words: any(w in toks for w in words)

    # 1. Pitched Percussion / Mallets VOR Drums prüfen (damit "pitched percussion" nicht auf Drums landet!)
    if (
        "pitched percussion" in norm
        or has_any(
            "marimba", "vibraphone", "vibe", "vibes", "xylo", "xylophone",
            "glock", "glockenspiel", "celes", "celesta", "celeste",
            "bell", "bells", "kalimba", "khalimba", "sansula", "tubular", "tubes",
        )
        or "music box" in norm
        or "steel tongue" in norm
    ):
        return "VOICE_KEYS_PIANO"

    # 2. Drums & ungestimmte Percussion (inkl. Percussion-Vollwort, Bdrum, Cymb, Ride, Snares, Metals, Dr Ens)
    if (
        has_any(
            "hihat", "hihats", "hat", "hats", "openhat", "kick", "kicks",
            "snare", "snares", "snr", "clap", "claps", "cymb", "cymbal", "cymbals",
            "crash", "ride", "tom", "toms", "taiko", "taikos", "timp", "timpani",
            "tiki", "dhol", "dhols", "djun", "djembe", "shaker", "shakers",
            "tamb", "tambourine", "rim", "rimshot", "gong", "gongs",
            "perc", "percs", "percussion", "percussions", "drum", "drums",
            "drumkit", "drumkits", "bdrum", "bd", "hit", "hits", "impact", "impacts", "metals",
        )
        or "hi hat" in norm
        or "off snare" in norm
        or "epic dr" in norm
        or "dr ens" in norm
        or "bass drum" in norm
    ):
        return "VOICE_DRUMS_PERC"

    # 3. Holzbläser VOR Bass prüfen (damit Bassoon / Basson / Cbsn nicht als Bass gelten!)
    if (
        has_any(
            "woodwind", "woodwinds", "woods", "ww",
            "flute", "flutes", "fl", "flt", "piccolo", "picc",
            "oboe", "oboes", "ob",
            "clarinet", "clarinets", "clar", "cl",
            "bassoon", "bassoons", "basson", "bsn", "cbsn",
            "sax", "saxophone", "recorder", "duduk", "whistle", "panflute",
        )
        or "english horn" in norm
        or "cor anglais" in norm
    ):
        return "VOICE_WOODWINDS_SHORT" if is_short else "VOICE_WOODWINDS_LONG"

    # 4. Gitarre / Harfe / Zupfinstrumente
    if has_any(
        "harp", "guitar", "guitars", "gitar", "gtr", "lute", "banjo",
        "mandolin", "pluck", "plucks", "plucke", "sitar", "oud", "santoor", "koto", "guzheng",
    ):
        return "VOICE_GUITAR_PLUCKED"

    # 5. Explizite Bässe (inkl. 808, Double Bass / Db, Basses, Sub Bass, SnBass)
    if (
        has_any("808", "bassline", "contrabass", "db", "basses")
        or "sub bass" in norm
        or "bass loop" in norm
        or "synth bass" in norm
        or "syth bass" in norm
        or "electric bass" in norm
        or "double bass" in norm
        or "rezz bass" in norm
        or "sn bass" in norm
    ):
        return "VOICE_BASS"

    # 6. Streicher (inkl. Vln/Vla/Va/Celli/Str/Pizz/Piz/Pizzacato/Morin Khuur)
    if (
        has_any(
            "violin", "violins", "violine", "vln", "vlns", "vlni", "vlnii",
            "viola", "violas", "vla", "va",
            "cello", "cellos", "celli", "vc", "vcl",
            "string", "strings", "str", "quartet", "sq",
            "gheych", "pizz", "piz", "pizzicato", "pizzacato",
        )
        or "morin khuur" in norm
        or bool(re.search(r"(?:^|_)st_", txt.lower()))
    ):
        return "VOICE_STRINGS_SHORT" if is_short else "VOICE_STRINGS_LONG"

    # 7. Blechbläser (inkl. Brases-Tippfehler, Hrn, Tpt, Trp, Tp, Trb, Trmb, Trm, Btrb, Tenorhorn, Tubas, Braam)
    if has_any(
        "brass", "brases", "br", "braam", "braams",
        "horn", "horns", "hrn", "hn", "hns", "fhn", "tenorhorn",
        "trumpet", "trumpets", "trump", "tromp", "tpt", "tpts", "trp", "tp",
        "trombone", "trombones", "tromb", "trb", "trmb", "trm", "tbn", "btrb",
        "tuba", "tubas", "tba", "flugel", "cornet", "cimbas", "cimbasso",
    ):
        return "VOICE_BRASS_SHORT" if is_short else "VOICE_BRASS_LONG"

    # 8. Chor / Vocal
    if has_any("choir", "chor", "vocal", "vocals", "voice", "voices", "soprano", "alto", "vox", "chant"):
        return "VOICE_CHOIR_VOCAL"

    # 9. Allgemeiner Bass
    if has_any("bass", "sub"):
        return "VOICE_BASS"

    # 10. Synth / Pads / Leads / Arps / Stabs
    if has_any("synth", "syth", "pad", "pads", "lead", "leads", "serum", "nexus", "dx7", "cs80", "moog", "arp", "arps", "stab", "stabs", "saw", "supersaw"):
        return "VOICE_SYNTH"

    # 11. Piano / Keys / Orgel (bei alleinstehendem "key" ausschließen, dass es "Key C Minor" / "Key F#m" ist!)
    if has_any("piano", "pianos", "keys", "epiano", "grand", "rhodes", "wurli", "wurlitzer", "organ", "harpsichord", "clav") or (
        "key" in toks and not re.search(r"\bkey\s+[a-g][#b]?(?:m|min|maj|minor|major)?\b", norm)
    ):
        return "VOICE_KEYS_PIANO"

    # 12. FX / Texturen / Drones
    if has_any("drone", "atmos", "atmo", "atmosphere", "texture", "fx", "riser", "sweep", "drops"):
        return "VOICE_FX_OTHER"

    return None


def infer_library_track_voice(
    track_name: str,
    relative_path: str,
    median_dur_beats: float,
    gm_program: int | None = None,
    is_drum_channel: bool = False,
    prefer_filename_stem: bool = False,
) -> str:
    """Bestimmt für Library-MIDIs (ohne .txt) sauber die passende der 13 kanonischen Stimmen.

    Priorität (damit z. B. Elternordner wie `PIANO AND STRINGS` niemals eine `01_choir.mid` überschreiben):
      1. MIDI-Kanal 9 -> immer VOICE_DRUMS_PERC
      2. Bei Kit-Einzelstems (`prefer_filename_stem=True`): Dateiname (Stem) vor altem DAW-Spurnamen
      3. Nicht-generischer Spurname
      4. Explizites GM-Programm (> 0, inkl. Timpani=47, Harp=46, Pizz=45)
      5. Dateiname (Stem)
      6. Elternordner-Pfad
      7. Fallback VOICE_KEYS_PIANO (passt auch für GM 0 Acoustic Grand Piano)
    """
    if is_drum_channel:
        return "VOICE_DRUMS_PERC"

    tn_raw = (track_name or "").strip()
    tn = tn_raw.lower()
    rp_raw = relative_path.replace("\\", "/")
    rp = rp_raw.lower()
    p_obj_raw = Path(rp_raw)
    stem_name = p_obj_raw.stem
    parent_path = p_obj_raw.parent.as_posix() if str(p_obj_raw.parent) != "." else ""

    short_norm, short_toks = _tokenize_voice_text(f"{tn_raw} {stem_name}")
    is_short = median_dur_beats <= 0.42 or bool(
        re.search(r"spic|stac|pizz|marc|short|ostinato|runs?|arp|pluck", short_norm)
    ) or any(t in short_toks for t in ("stc", "piz"))

    if prefer_filename_stem:
        v_stem_first = _match_voice_from_text(stem_name, is_short)
        if v_stem_first:
            return v_stem_first

    # 2. Spurname (wenn aussagekräftig)
    if tn and not _GENERIC_TRACK_NAME_RE.match(tn):
        v_track = _match_voice_from_text(tn_raw, is_short)
        if v_track:
            return v_track

    # 3. Explizites GM-Programm (> 0)
    gm_fam, force_short = _gm_program_to_family(gm_program)
    eff_short = is_short or force_short
    if gm_fam == "strings":
        return "VOICE_STRINGS_SHORT" if eff_short else "VOICE_STRINGS_LONG"
    if gm_fam == "brass":
        return "VOICE_BRASS_SHORT" if eff_short else "VOICE_BRASS_LONG"
    if gm_fam == "woodwinds":
        return "VOICE_WOODWINDS_SHORT" if eff_short else "VOICE_WOODWINDS_LONG"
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
    if gm_fam == "keys":
        return "VOICE_KEYS_PIANO"
    if gm_fam == "fx_other":
        return "VOICE_FX_OTHER"

    # 4. Dateiname (Stem) — z. B. "01_choir", "03_Big Brass Fm 70Bpm"
    v_stem = _match_voice_from_text(stem_name, is_short)
    if v_stem:
        return v_stem

    # 5. Elternordner-Pfad — z. B. "Orchestral/Instruments/Strings/..."
    is_short_parent = is_short or bool(re.search(r"/runs/|spic|stac|pizz", f"/{parent_path.lower()}/"))
    v_parent = _match_voice_from_text(parent_path, is_short_parent)
    if v_parent:
        return v_parent

    if "/runs/" in f"/{rp}":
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
    *,
    is_merged_kit: bool = False,
    active_tracks: int = 1,
    total_bars: int = 0,
) -> dict[str, Any]:
    """Erzeugt virtuelle Metadaten im Sidecar-Format für Library-MIDIs & gemergte Kits."""
    genre = infer_genre_from_path(relative_path)
    stem = Path(relative_path).stem
    piece_type = infer_type_from_path(
        relative_path,
        has_sidecar=False,
        is_merged_kit=is_merged_kit,
        active_tracks=active_tracks,
        total_bars=total_bars,
    )
    tier = infer_tier_from_path(relative_path, has_sidecar=False, is_merged_kit=is_merged_kit)
    moods = infer_moods_from_path(relative_path)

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
        "herkunft": "kit_merged" if is_merged_kit else "library",
        "dateityp": piece_type,
        "tier": tier,
        "hauptstil": genre,
        "substil": [],
        "stimmung": moods,
        "tonart": tonart,
        "tempo_bpm": round(bpm) if bpm else None,
    }


def median_beats_from_durations(durations_ticks: list[int], ppqn: int) -> float:
    if not durations_ticks or ppqn <= 0:
        return 1.0
    med = statistics.median(durations_ticks)
    return float(med) / float(ppqn)
