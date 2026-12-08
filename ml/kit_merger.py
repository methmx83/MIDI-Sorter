"""Automatisches Kit-Stem-Merging für Construction Kits (Cinematic, Ulti-kit, Mixed, Trap, Orchestral).

Erkennt zusammengehörige Einzel-Stems automatisch (ohne händische Arbeit!) und führt sie
synchron auf Beat 1 (einheitliches 480-PPQN-Raster) zu vollwertigen Mehrspur-Arrangements zusammen:
  1. Ordner-basierte Kits (z. B. `Kits/Cinematic/03 - Balteria - Fm 70Bpm/*`,
     `Kits/Mixed/_A_New_Hope_(Key_F_Minor)/*`, `Kits/upb/Bronze Dm 140/Midi/*`,
     `Kits/PIANO AND STRINGS/01_STITCHES_87_BPM/*`, `Kits/Trap-Kits/Trap 1 - Am 4 Bars/*`)
  2. Flache Präfix-Kits (z. B. `Kits/Ulti-kit/Atmospheric 1_Arp 1_A Minor.mid` + `_Bass 1_` + `_Melody 1_`)
  3. Master-Schutz (`Orchestral/Kits/Kit 01..05`): Erkennt vorhandene `All_Tracks`-Dateien und
     verhindert, dass abgeschnittene Takt-Schnipsel (`Bars_25-33`) blind auf Takt 1 gestapelt werden!
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tokenizer import (
    ExtractedNote,
    TokenizedSong,
    extract_notes_from_midi,
    tokenize_extracted_notes,
)

TARGET_MERGE_PPQN = 480

_ALL_TRACKS_RE = re.compile(
    r"(?:all[_\s-]*tracks?|all[_\s-]*midis?|consolidated[_\s-]*kit"
    r"|full[_\s-]*(?:mix|kit|song|track|arrangement)|master[_\s-]*mix)",
    re.IGNORECASE,
)
_BAR_SLICE_RE = re.compile(r"bars?[_\s-]*\d+\s*[-_]\s*\d+", re.IGNORECASE)
_KIT_DIR_SEG_RE = re.compile(r"^(?:kits?(?:[-_\s]*\d+)?|ulti-kit|drum[-_\s]?kits?)$", re.IGNORECASE)
# Erkennt flache Pack-Präfixe wie "OS_LDS_138_C#m_Sword_Piano" -> Song-Gruppe "138_C#m_Sword"
_PACK_SONG_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z0-9]+_){1,3}(\d{2,3}_[A-Ga-g][#b]?(?:min|maj|m)?_[A-Za-z0-9]+)_",
    re.IGNORECASE,
)


@dataclass
class MergedKitSpec:
    """Beschreibt eine erkannte Gruppe von Kit-Stems, die zu 1 Arrangement gemerged wird."""

    kit_id: str
    title: str
    relative_kit_path: str  # Virtueller Pfad für Genre-, Mood-, BPM-, Tonart- & Typ-Erkennung
    stems: list[tuple[str, str]]  # Liste von (abs_midi_path, rel_posix_path)


def is_kit_relative_path(rel_posix: str) -> bool:
    """Prüft, ob eine Datei innerhalb eines Kit-Bereichs liegt (z. B. `Kits/...`, `Orchestral/Kits*`, `DRUMS/Drumkits`, `Orchestral/Rhythms Loops`)."""
    parts = [p.strip().lower() for p in rel_posix.replace("\\", "/").split("/")[:-1] if p.strip()]
    has_orchestral = any("orchestr" in seg for seg in parts)
    for seg in parts:
        if (
            _KIT_DIR_SEG_RE.match(seg)
            or seg.endswith("-kits")
            or seg.endswith("_kits")
            or re.search(r"(?:-kits|_kits)-\d+$", seg)
        ):
            return True
        if has_orchestral and seg in ("rhythms loops", "rhythm loops", "rhythms-loops"):
            return True
    return False


def _kit_depth_below_kits_root(rel_posix: str) -> int:
    """Wie viele Ordnerebenen unterhalb des `Kits`-Ordners liegt die Datei?

    Beispiele:
      - `Kits/Drill_Kits/OS_LDS_138_C#m_Sword_Piano.mid` -> depth 1 (flacher Kategorie-Ordner!)
      - `Kits/Cinematic/03 - Balteria/03_Piano.mid`      -> depth 2 (eigener Song-Ordner!)
      - `Kits/Cinematic/Kit 01 - Analyse/MIDI/Piano.mid` -> depth 3 (Song-Ordner + MIDI-Unterordner!)
      - `Orchestral/Kits/Kit 01/01_All_Tracks.mid`       -> depth 1 (Song-Ordner direkt unter Orchestral/Kits!)
    """
    parts = [p.strip() for p in rel_posix.replace("\\", "/").split("/")[:-1] if p.strip()]
    for idx, seg in enumerate(parts):
        if _KIT_DIR_SEG_RE.match(seg):
            return len(parts) - idx - 1
    return len(parts)


def _extract_flat_kit_prefix(filename_stem: str) -> str | None:
    """Extrahiert den Song-Präfix bei flachen Kit-Ordnern wie `Kits/Drill_Kits` oder `Dark 1..5`.

    Beispiele:
      - `OS_LDS_138_C#m_Sword_Piano`  -> `138_C#m_Sword`
      - `Atmospheric 1_Arp 1_A Minor` -> `Atmospheric 1`
      - `Victory_F#m_140_Arp`         -> `Victory`
    """
    cleaned = filename_stem.strip()
    m_pack = _PACK_SONG_PREFIX_RE.match(cleaned)
    if m_pack:
        return m_pack.group(1).strip()
    if "_" in cleaned:
        prefix = cleaned.split("_", 1)[0].strip()
        if len(prefix) >= 2:
            return prefix
    if " - " in cleaned:
        prefix = cleaned.split(" - ", 1)[0].strip()
        if len(prefix) >= 2:
            return prefix
    return None


def _friendly_kit_title(folder_rel: str, prefix: str | None = None) -> str:
    if prefix:
        return prefix.strip()
    parts = [p for p in folder_rel.replace("\\", "/").split("/") if p]
    if not parts:
        return "Kit Arrangement"
    last = parts[-1]
    if last.lower() in ("midi", "midis", "mid", "stems") and len(parts) >= 2:
        return parts[-2].strip()
    return last.strip()


def _kit_group_id(key: str) -> str:
    digest = hashlib.sha1(key.lower().encode("utf-8")).hexdigest()[:10]
    return f"kit-{digest}"


def plan_kit_merges(
    all_files: list[tuple[str, str | None, str]],
) -> tuple[list[tuple[str, str | None, str]], list[MergedKitSpec], dict[str, int]]:
    """Trennt reguläre Dateien von Kit-Stems und plant automatische Kit-Merges.

    Input-Einträge: `(abs_midi_path, abs_txt_or_none, rel_posix_path)`
    Rückgabe:
      - `standalone_files`: Reguläre MIDIs + erkannte `All_Tracks`-Master-Dateien
      - `merged_kits`: Liste von `MergedKitSpec` (jeweils 2..40 zusammengehörige Stems)
      - `stats`: Zähler für transparente Anzeige (`kit_stems_merged`, `kit_arrangements_planned`, `kit_slices_skipped`)
    """
    standalone: list[tuple[str, str | None, str]] = []
    kit_by_folder: dict[str, list[tuple[str, str | None, str]]] = {}

    for entry in all_files:
        abs_midi, abs_txt, rel_posix = entry
        # Dateien mit manueller `.txt`-Sidecar-Datei niemals blind zusammenmergen
        if abs_txt or not is_kit_relative_path(rel_posix):
            standalone.append(entry)
            continue
        parent_rel = Path(rel_posix).parent.as_posix()
        kit_by_folder.setdefault(parent_rel, []).append(entry)

    merged_kits: list[MergedKitSpec] = []
    stems_merged = 0
    slices_skipped = 0
    masters_kept = 0

    for folder_rel, items in sorted(kit_by_folder.items()):
        # 1. Prüfen, ob bereits eine fertige `All_Tracks` / `Full` Master-Datei im Ordner liegt
        masters = [it for it in items if _ALL_TRACKS_RE.search(Path(it[2]).stem)]
        if masters:
            for m_it in masters:
                standalone.append(m_it)
                masters_kept += 1
            # Überlappende Takt-Schnipsel (`Bars_25-33`) desselben Kits überspringen (verhindert Duplikate & Kollisionen)
            for other in items:
                if other in masters:
                    continue
                if _BAR_SLICE_RE.search(Path(other[2]).stem):
                    slices_skipped += 1
                else:
                    # Einzelne sonstige Stems, wenn es ein All_Tracks-Master gibt, ebenfalls nicht doppelt aufnehmen
                    slices_skipped += 1
            continue

        # Einzelne Datei im Ordner -> kein Merge möglich
        if len(items) < 2:
            standalone.extend(items)
            continue

        # 2. Prüfen: Ist das ein flacher Multi-Kit-Ordner (wie `Kits/Ulti-kit` mit 531 Dateien)
        #    oder ein einzelner Song-Kit-Ordner (wie `Kits/Cinematic/03 - Balteria - Fm 70Bpm`)?
        sample_depth = _kit_depth_below_kits_root(items[0][2])
        is_flat_multi_kit = len(items) > 36 or (sample_depth <= 1 and len(items) > 16)

        if is_flat_multi_kit:
            by_prefix: dict[str, list[tuple[str, str | None, str]]] = {}
            prefix_display: dict[str, str] = {}
            ungrouped: list[tuple[str, str | None, str]] = []
            for it in items:
                pref = _extract_flat_kit_prefix(Path(it[2]).stem)
                if pref:
                    key = pref.lower()
                    by_prefix.setdefault(key, []).append(it)
                    prefix_display.setdefault(key, pref)
                else:
                    ungrouped.append(it)

            for key, grp in sorted(by_prefix.items()):
                if 2 <= len(grp) <= 40:
                    disp = prefix_display[key]
                    # Virtueller Pfad enthält Ordner + Präfix + ersten Dateinamen (enthält oft Tonart & BPM!)
                    first_stem = Path(grp[0][2]).stem.strip()
                    virt_rel = f"{folder_rel}/{disp}/{first_stem}.mid"
                    merged_kits.append(
                        MergedKitSpec(
                            kit_id=_kit_group_id(f"{folder_rel}/{key}"),
                            title=disp,
                            relative_kit_path=virt_rel,
                            stems=[(it[0], it[2]) for it in sorted(grp, key=lambda x: x[2].lower())],
                        )
                    )
                    stems_merged += len(grp)
                else:
                    standalone.extend(grp)
            standalone.extend(ungrouped)
        else:
            # 3. Standard-Kit-Ordner: Alle Stems in diesem Ordner gehören synchron zu 1 Song!
            title = _friendly_kit_title(folder_rel)
            first_stem = Path(items[0][2]).stem.strip()
            virt_rel = f"{folder_rel}/{title} ({first_stem}).mid"
            merged_kits.append(
                MergedKitSpec(
                    kit_id=_kit_group_id(folder_rel),
                    title=title,
                    relative_kit_path=virt_rel,
                    stems=[(it[0], it[2]) for it in sorted(items, key=lambda x: x[2].lower())],
                )
            )
            stems_merged += len(items)

    stats = {
        "kit_arrangements_planned": len(merged_kits),
        "kit_stems_merged": stems_merged,
        "kit_masters_kept": masters_kept,
        "kit_slices_skipped": slices_skipped,
    }
    return standalone, merged_kits, stats


def tokenize_merged_kit(spec: MergedKitSpec) -> TokenizedSong:
    """Liest alle Stems eines Kits, normiert sie auf 480 PPQN und tokenisiert sie als 1 Mehrspur-Arrangement."""
    all_notes: list[ExtractedNote] = []
    all_voice_mapping: list[dict[str, Any]] = []
    first_tempos: list[tuple[int, float]] = []
    first_time_sigs: list[tuple[int, int, int]] = []
    track_offset = 0

    for abs_midi_str, rel_posix in spec.stems:
        try:
            notes, vmap, tempos, time_sigs, _ppqn = extract_notes_from_midi(
                Path(abs_midi_str),
                sidecar_meta=None,
                relative_path_hint=rel_posix,
                target_ppqn=TARGET_MERGE_PPQN,
                track_index_offset=track_offset,
                prefer_filename_stem=True,
            )
        except Exception:
            continue

        if not notes:
            continue

        all_notes.extend(notes)
        all_voice_mapping.extend(vmap)
        track_offset += max(1, len(vmap))

        if not first_tempos and tempos:
            first_tempos = tempos
        if not first_time_sigs and time_sigs:
            first_time_sigs = time_sigs

    return tokenize_extracted_notes(
        notes=all_notes,
        voice_mapping=all_voice_mapping,
        tempos=first_tempos,
        time_sigs=first_time_sigs,
        ppqn=TARGET_MERGE_PPQN,
        relative_path_hint=spec.relative_kit_path,
        sidecar_meta=None,
        is_merged_kit=True,
    )
