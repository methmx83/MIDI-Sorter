"""Eigenständiger PyTorch-Trainings-Worker v2 für Auftakt-AI-MIDI.

Läuft als sauber isolierter Subprozess (gestartet vom FastAPI-Backend oder direkt
im Terminal), trainiert auf der RTX 5090 mit:
  - bf16 + TF32 + PyTorch SDPA (FlashAttention)
  - Sequence Packing (füllt 4096er-Kontexte bis ~98 % mit echter Musik statt PAD!)
  - Gradient Accumulation (große, stabile effektive Batch-Sizes für lange Runs)
  - Automatischem Gradient Checkpointing bei Large (~114M) & XL (~254M)
  - Verlustfreier Pitch- & Tonart-Augmentation je gepacktem Song
  - Echter Epochen- & Nicht-PAD-Token-Zählung in `status.json` & `metrics.jsonl`
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VAL_EVAL_VERSION = 2

# Windows-Subprozesse nutzen oft cp1252 für stdout -> sicher auf UTF-8 umstellen
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Isolierten PyTorch-Cache setzen (verhindert Konflikte mit globalen Env-Vars z. B. von Unsloth)
_LOCAL_TORCH_CACHE = Path(__file__).resolve().parent / ".torch_cache"
_LOCAL_TORCH_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(_LOCAL_TORCH_CACHE)

import numpy as np
import torch

from .model import MidiTransformer, ModelConfig
from .tokenizer import TONIC_NAMES


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02 + min(0.08, attempt * 0.01))
    try:
        path.write_text(text, encoding="utf-8")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path

    def log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode("ascii"), flush=True)


# ---------------------------------------------------------------------------
# Schnelle, verlustfreie Pitch- & Tonart-Transponierung per Lookup-Tabelle
# ---------------------------------------------------------------------------


def build_transpose_luts(
    token_to_id: dict[str, int],
    max_shift: int,
) -> dict[int, np.ndarray]:
    """Erstellt für jede Halbton-Verschiebung eine schnelle 1D-Lookup-Tabelle.

    - `PITCH_p` -> `PITCH_(p + shift)` (innerhalb 0..127 geklemmt)
    - `KEY_<tonic>_MAJ/MIN` -> `KEY_<(tonic + shift) % 12>_MAJ/MIN`
    - `DRUM_*`, `VOICE_*`, `HAS_*`, `TYPE_*`, `TIER_*`, `BAR`, `POS_*`, `VEL_*`, `DUR_*`,
      `GENRE_*`, `MOOD_*` bleiben unverändert!
    """
    vocab_size = len(token_to_id)
    luts: dict[int, np.ndarray] = {}

    for shift in range(-max_shift, max_shift + 1):
        lut = np.arange(vocab_size, dtype=np.int64)
        if shift != 0:
            for p in range(128):
                src = token_to_id.get(f"PITCH_{p}")
                if src is not None:
                    shifted_p = max(0, min(127, p + shift))
                    dst = token_to_id.get(f"PITCH_{shifted_p}", src)
                    lut[src] = dst

            for idx, tonic in enumerate(TONIC_NAMES):
                new_tonic = TONIC_NAMES[(idx + shift) % 12]
                for mode in ("MAJ", "MIN"):
                    src = token_to_id.get(f"KEY_{tonic}_{mode}")
                    dst = token_to_id.get(f"KEY_{new_tonic}_{mode}")
                    if src is not None and dst is not None:
                        lut[src] = dst
        luts[shift] = lut

    return luts


# ---------------------------------------------------------------------------
# Takt-ausgerichtetes Window-Sampling mit Sequence Packing & Curated-Gewichtung
# ---------------------------------------------------------------------------


class MidiBatchSampler:
    """Zieht Trainings-Batches aus `.npy` + `*_index.json`, immer an BAR-Grenzen ausgerichtet.

    Bei aktiviertem `pack_sequences=True`:
    - Lange Stücke (z. B. SymphonyNet-Partituren) füllen das 4096er-Fenster zu 100 % allein.
    - Kürzere Stücke (z. B. 8-Takt-Loops, 3,5-Takt-Phrasen) werden lückenlos hintereinander
      in das Fenster gepackt (jedes mit eigenem Header & eigener zufälliger Transponierung!),
      sauber getrennt durch `EOS` mit ignoriertem Cross-Song-Loss (`y[eos_pos] = pad_id`).
    """

    def __init__(
        self,
        tokens: np.ndarray,
        song_index: list[dict[str, Any]],
        context_len: int,
        pad_id: int,
        eos_id: int = 2,
        transpose_luts: dict[int, np.ndarray] | None = None,
        transpose_range: int = 0,
        pack_sequences: bool = True,
        curated_boost: float = 2.0,
        seed: int = 42,
    ):
        self.tokens = tokens
        self.songs = [s for s in song_index if s.get("token_count", 0) > 8]
        self.context_len = context_len
        self.pad_id = pad_id
        self.eos_id = eos_id
        self.transpose_luts = transpose_luts or {}
        self.transpose_range = max(0, int(transpose_range))
        self.pack_sequences = bool(pack_sequences)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.last_val_type_counts: dict[str, int] = {}

        # Sanfte Gewichtung nach sqrt(Token-Länge) + dezenter Fokus-Boost für TIER_CURATED (Kits, BEST, Eigene)
        weights: list[float] = []
        for s in self.songs:
            tok_c = max(16, int(s.get("token_count") or 64))
            w = math.sqrt(tok_c / 256.0)
            if curated_boost > 1.0 and s.get("tier_token") == "TIER_CURATED":
                w *= float(curated_boost)
            weights.append(max(0.05, w))
        total_w = sum(weights) or 1.0
        self.probs = [w / total_w for w in weights]
        # Vorberechnete kumulative Gewichte: O(log N) statt O(N) pro Ziehung (spart Millionen Iterationen/Step!)
        self.cum_weights = list(itertools.accumulate(self.probs))

    def _extract_segment(
        self,
        song: dict[str, Any],
        max_len: int,
        *,
        bar_pick_idx: int | None = None,
        start_from_beginning_prob: float = 0.25,
    ) -> np.ndarray:
        """Extrahiert `[Header] + [Body ab BAR]` eines Songs (ohne Padding, max. `max_len` Tokens)."""
        start_abs = int(song["start"])
        end_abs = int(song["end"])
        header_ids = song.get("header_ids") or []
        bar_offsets = song.get("bar_offsets") or []
        header_len = len(header_ids)

        body_budget = max(8, max_len - header_len)

        if bar_offsets:
            if bar_pick_idx is None:
                if self.rng.random() < start_from_beginning_prob or len(bar_offsets) <= 1:
                    chosen_rel = int(bar_offsets[0])
                else:
                    # Bei langen Songs nicht nur die allerletzten 2 Takte ziehen, wenn viel Budget da ist
                    chosen_rel = int(self.rng.choice(bar_offsets))
            else:
                chosen_rel = int(bar_offsets[bar_pick_idx % len(bar_offsets)])
            abs_pos = start_abs + chosen_rel
        else:
            abs_pos = start_abs + header_len

        body_slice = self.tokens[abs_pos : min(end_abs, abs_pos + body_budget)]

        if header_len > 0:
            h_len = min(header_len, max_len)
            copy_len = min(len(body_slice), max_len - h_len)
            seg = np.empty(h_len + copy_len, dtype=np.int64)
            seg[:h_len] = header_ids[:h_len]
            if copy_len > 0:
                seg[h_len:] = body_slice[:copy_len]
            return seg

        copy_len = min(len(body_slice), max_len)
        return body_slice[:copy_len].astype(np.int64, copy=True)

    def _maybe_transpose(self, seg: np.ndarray) -> np.ndarray:
        if self.transpose_range > 0 and self.transpose_luts:
            shift = self.rng.randint(-self.transpose_range, self.transpose_range)
            if shift != 0 and shift in self.transpose_luts:
                return self.transpose_luts[shift][seg]
        return seg

    def _extract_unpacked_pair(
        self, song: dict[str, Any], bar_pick_idx: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        seg = self._extract_segment(song, self.context_len + 1, bar_pick_idx=bar_pick_idx)
        x_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
        y_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
        n_pairs = min(max(0, len(seg) - 1), self.context_len)
        if n_pairs > 0:
            x_row[:n_pairs] = seg[:n_pairs]
            y_row[:n_pairs] = seg[1 : n_pairs + 1]
        return x_row, y_row

    def _sample_packed_row(self) -> tuple[np.ndarray, np.ndarray]:
        x_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
        y_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
        cursor = 0
        max_packs = 24  # Obergrenze gegen Endlosschleifen bei defekten Daten

        for pack_idx in range(max_packs):
            remaining = self.context_len - cursor
            if remaining < 24:
                break

            song = self.rng.choices(self.songs, cum_weights=self.cum_weights, k=1)[0]
            start_prob = 0.25 if pack_idx == 0 else 0.55
            seg = self._extract_segment(song, remaining + 1, start_from_beginning_prob=start_prob)
            if len(seg) < 4:
                continue
            seg = self._maybe_transpose(seg)

            n_pairs = min(len(seg) - 1, remaining)
            x_row[cursor : cursor + n_pairs] = seg[:n_pairs]
            y_row[cursor : cursor + n_pairs] = seg[1 : n_pairs + 1]
            cursor += n_pairs

            if not self.pack_sequences or cursor >= self.context_len:
                break

            # Saubere Dokumentgrenze zwischen gepackten Songs:
            # Input bekommt EOS als sichtbares Trenn-Token, Target bleibt PAD (Loss wird an der Grenze ignoriert!)
            if cursor < self.context_len:
                x_row[cursor] = self.eos_id
                y_row[cursor] = self.pad_id
                cursor += 1

        return x_row, y_row

    def sample_train_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_np = np.empty((batch_size, self.context_len), dtype=np.int64)
        y_np = np.empty((batch_size, self.context_len), dtype=np.int64)

        if self.pack_sequences:
            for i in range(batch_size):
                xr, yr = self._sample_packed_row()
                x_np[i] = xr
                y_np[i] = yr
        else:
            chosen_songs = self.rng.choices(self.songs, cum_weights=self.cum_weights, k=batch_size)
            for i, song in enumerate(chosen_songs):
                seg = self._extract_segment(song, self.context_len + 1)
                seg = self._maybe_transpose(seg)
                x_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
                y_row = np.full(self.context_len, self.pad_id, dtype=np.int64)
                n_pairs = min(max(0, len(seg) - 1), self.context_len)
                if n_pairs > 0:
                    x_row[:n_pairs] = seg[:n_pairs]
                    y_row[:n_pairs] = seg[1 : n_pairs + 1]
                x_np[i] = x_row
                y_np[i] = y_row

        return torch.from_numpy(x_np), torch.from_numpy(y_np)

    def build_fixed_val_batches(
        self, batch_size: int, max_batches: int = 16
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Erstellt feste, reproduzierbare & über alle Musiktypen ausgewogene Validierungs-Fenster.

        Verhindert, dass durch die Reihenfolge in `val_index.json` nur die ersten Kits/Loops
        validiert werden: Jeder vorhandene `TYPE_*` (Symphony, Phrase, Loop, Kit, Rhythm, Own)
        erhält ein faires Kontingent, gemischt über alle Genres & deterministisch reproduzierbar.
        """
        if not self.songs:
            self.last_val_type_counts = {}
            return []

        val_rng = random.Random(self.seed + 101)
        target_windows = max(batch_size, batch_size * max_batches)

        # Songs nach Typ gruppieren und jede Gruppe deterministisch mischen (mischt auch alle Genres!)
        by_type: dict[str, list[dict[str, Any]]] = {}
        for song in self.songs:
            t_tok = str(song.get("type_token") or "TYPE_SYMPHONY")
            by_type.setdefault(t_tok, []).append(song)
        for t_tok in sorted(by_type.keys()):
            val_rng.shuffle(by_type[t_tok])

        type_keys = sorted(by_type.keys())
        n_types = len(type_keys)

        # Fairer Mix: Mindest-Kontingent pro Typ + restliche Fenster proportional zur Gruppengröße
        if len(self.songs) <= target_windows:
            # Kleiner Datensatz (z. B. OWN-COMPOSITIONS): alle Val-Songs gleichmäßig mit mehreren Takten abdecken
            alloc = {t_tok: max(1, round(target_windows * len(by_type[t_tok]) / len(self.songs))) for t_tok in type_keys}
        else:
            floor_each = max(4, min(14, target_windows // max(1, n_types * 2)))
            alloc: dict[str, int] = {}
            used = 0
            for t_tok in type_keys:
                take = min(len(by_type[t_tok]), floor_each)
                alloc[t_tok] = take
                used += take

            rem = max(0, target_windows - used)
            if rem > 0:
                caps = {t_tok: max(0, len(by_type[t_tok]) - alloc[t_tok]) for t_tok in type_keys}
                cap_sum = sum(caps.values())
                if cap_sum > 0:
                    for t_tok in type_keys:
                        extra = min(caps[t_tok], int(round(rem * (caps[t_tok] / cap_sum))))
                        alloc[t_tok] += extra
                    # Rundungsrest auffüllen
                    cur_sum = sum(alloc.values())
                    for t_tok in sorted(type_keys, key=lambda k: len(by_type[k]), reverse=True):
                        if cur_sum >= target_windows:
                            break
                        add = min(len(by_type[t_tok]) - alloc[t_tok], target_windows - cur_sum)
                        if add > 0:
                            alloc[t_tok] += add
                            cur_sum += add

        windows: list[tuple[np.ndarray, np.ndarray, str]] = []
        type_counts: Counter[str] = Counter()

        for t_tok in type_keys:
            bucket = by_type[t_tok]
            want = max(1, alloc.get(t_tok, 1))
            per_song = max(1, math.ceil(want / max(1, len(bucket))))
            collected = 0
            for song in bucket:
                bar_offsets = song.get("bar_offsets") or [0]
                step = max(1, len(bar_offsets) // per_song)
                for k in range(0, len(bar_offsets), step):
                    xr, yr = self._extract_unpacked_pair(song, bar_pick_idx=k)
                    windows.append((xr, yr, t_tok))
                    type_counts[t_tok] += 1
                    collected += 1
                    if collected >= want:
                        break
                if collected >= want:
                    break

        # Fenster mischen, damit kurze Loops & lange Symphonien gleichmäßig über alle Val-Batches liegen
        val_rng.shuffle(windows)
        if len(windows) > target_windows:
            windows = windows[:target_windows]
            type_counts = Counter(w[2] for w in windows)

        self.last_val_type_counts = dict(type_counts.most_common())

        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(0, len(windows), batch_size):
            chunk = windows[i : i + batch_size]
            x_chunk = np.stack([c[0] for c in chunk], axis=0)
            y_chunk = np.stack([c[1] for c in chunk], axis=0)
            batches.append((torch.from_numpy(x_chunk), torch.from_numpy(y_chunk)))
        return batches


def compute_cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    min_lr = base_lr * 0.08
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (base_lr - min_lr)


def compute_session_resume_lr(
    step: int,
    start_step: int,
    total_steps: int,
    resume_start_lr: float,
    min_lr: float,
    micro_warmup: int = 50,
) -> float:
    """Sanfter Cosine-Decay über die verbleibenden Resume-Steps (kein sofortiger Absturz auf 10 %!)."""
    session_idx = max(0, step - start_step)
    session_len = max(1, total_steps - start_step)
    eff_warmup = min(micro_warmup, max(0, session_len // 10))
    if eff_warmup > 0 and session_idx < eff_warmup:
        # Sanfter Anlauf von min_lr..resume_start_lr (oder konstant, falls schon nah dran)
        frac = float(session_idx + 1) / float(eff_warmup)
        start_floor = max(min_lr, resume_start_lr * 0.5)
        return start_floor + frac * (resume_start_lr - start_floor)
    if session_idx >= session_len:
        return min_lr
    progress = float(session_idx - eff_warmup) / float(max(1, session_len - eff_warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (resume_start_lr - min_lr)


@torch.no_grad()
def evaluate_val_loss(
    model: MidiTransformer,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_bf16: bool,
    pad_id: int = 0,
) -> float | None:
    """Berechnet den exakt nach echten Musik-Tokens gewichteten Validierungs-Loss."""
    if not val_batches:
        return None
    model.eval()
    weighted_sum = 0.0
    total_real_tokens = 0
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    for x, y in val_batches:
        real_toks = int((y != pad_id).sum().item())
        if real_toks <= 0:
            continue
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            weighted_sum += float(loss.item()) * real_toks
            total_real_tokens += real_toks
    model.train()
    return (weighted_sum / total_real_tokens) if total_real_tokens > 0 else None


def save_checkpoint(
    path: Path,
    model: MidiTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float | None,
    real_tokens_seen: int,
    run_cfg: dict[str, Any],
    vocab_payload: dict[str, Any],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "val_eval_version": VAL_EVAL_VERSION,
            "real_tokens_seen": int(real_tokens_seen),
            "model_config": model.cfg.to_dict(),
            "run_config": run_cfg,
            "vocab": vocab_payload,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "saved_at": _utc_now(),
        },
        tmp,
    )
    for attempt in range(15):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 + min(0.2, attempt * 0.02))
    os.replace(tmp, path)


def run_training(run_dir: Path) -> None:
    cfg_path = run_dir / "run_config.json"
    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.jsonl"
    log_path = run_dir / "train.log"
    stop_signal = run_dir / "stop.signal"

    logger = Logger(log_path)
    run_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    status: dict[str, Any] = {
        "run_name": run_cfg["run_name"],
        "state": "starting",
        "pid": os.getpid(),
        "step": 0,
        "total_steps": int(run_cfg["max_steps"]),
        "train_loss": None,
        "val_loss": None,
        "best_val_loss": None,
        "lr": float(run_cfg["learning_rate"]),
        "tokens_per_sec": 0.0,
        "real_tokens_seen": 0,
        "epochs_seen": 0.0,
        "fill_ratio_pct": 0.0,
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "param_count": 0,
        "device": "cpu",
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "error": None,
    }
    _atomic_write_json(status_path, status)

    try:
        seed = int(run_cfg.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        snapshot_dir = Path(run_cfg["snapshot_dir"])
        vocab_payload = json.loads((snapshot_dir / "vocab.json").read_text(encoding="utf-8"))
        token_to_id: dict[str, int] = vocab_payload["token_to_id"]
        vocab_size = int(vocab_payload["vocab_size"])
        pad_id = int(token_to_id.get("PAD", 0))
        eos_id = int(token_to_id.get("EOS", 2))

        train_tokens = np.load(snapshot_dir / "train.npy")
        val_tokens = np.load(snapshot_dir / "val.npy")
        train_index = json.loads((snapshot_dir / "train_index.json").read_text(encoding="utf-8"))
        val_index = json.loads((snapshot_dir / "val_index.json").read_text(encoding="utf-8"))

        if len(train_index) == 0:
            raise ValueError("Train-Split enthält keine Songs.")

        train_tokens_total = max(1, int(train_tokens.size))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        model_cfg = ModelConfig(
            vocab_size=vocab_size,
            context_len=int(run_cfg["context_len"]),
            n_layer=int(run_cfg["n_layer"]),
            n_head=int(run_cfg["n_head"]),
            d_model=int(run_cfg["d_model"]),
            dropout=float(run_cfg.get("dropout", 0.12)),
            pad_token_id=pad_id,
        )

        # Optionales Resume / Fine-Tune laden
        resume_ckpt_path = run_cfg.get("resume_checkpoint")
        resume_mode = run_cfg.get("resume_mode", "resume")  # resume | finetune
        loaded_ckpt: dict[str, Any] | None = None
        if resume_ckpt_path:
            ckpt_file = Path(resume_ckpt_path)
            if not ckpt_file.exists():
                raise FileNotFoundError(f"Checkpoint nicht gefunden: {ckpt_file}")
            logger.log(f"Lade Checkpoint ({resume_mode}): {ckpt_file}")
            loaded_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            ckpt_cfg = ModelConfig.from_dict(loaded_ckpt["model_config"])
            if ckpt_cfg.vocab_size != vocab_size:
                raise ValueError(
                    f"Vocab-Konflikt: Checkpoint hat {ckpt_cfg.vocab_size} Tokens, "
                    f"Snapshot „{snapshot_dir.name}“ hat {vocab_size} Tokens (z. B. v1 vs. v2). "
                    "Bitte einen passenden Snapshot wählen oder ein neues Training von Null starten."
                )
            model_cfg = ckpt_cfg
            run_cfg["n_layer"] = model_cfg.n_layer
            run_cfg["n_head"] = model_cfg.n_head
            run_cfg["d_model"] = model_cfg.d_model
            run_cfg["context_len"] = model_cfg.context_len
            _atomic_write_json(cfg_path, run_cfg)

        model = MidiTransformer(model_cfg).to(device)
        param_count = model.count_parameters()

        # Automatisches Gradient Checkpointing für Large/XL bei langem Kontext (spart massiv VRAM!)
        use_grad_ckpt = bool(run_cfg.get("gradient_checkpointing", False)) or (
            param_count >= 90_000_000 and model_cfg.context_len >= 2048
        )
        model.set_gradient_checkpointing(use_grad_ckpt)

        decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(run_cfg.get("weight_decay", 0.05))},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=float(run_cfg["learning_rate"]),
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )

        start_step = 0
        best_val_loss: float | None = None
        real_tokens_seen = 0
        saved_resume_lr: float | None = None

        if loaded_ckpt is not None:
            model.load_state_dict(loaded_ckpt["model_state_dict"])
            if resume_mode == "resume":
                if "optimizer_state_dict" in loaded_ckpt:
                    optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
                    try:
                        saved_resume_lr = float(optimizer.param_groups[0].get("lr", 0.0))
                    except Exception:
                        saved_resume_lr = None
                start_step = int(loaded_ckpt.get("step", 0))
                ckpt_val_ver = int(loaded_ckpt.get("val_eval_version", 1))
                if ckpt_val_ver == VAL_EVAL_VERSION:
                    best_val_loss = loaded_ckpt.get("best_val_loss")
                else:
                    best_val_loss = None
                    logger.log(
                        "Hinweis: Ausgewogener Val-Mix v2 aktiv — best_val_loss wird frisch auf dem neuen Mix gemessen."
                    )
                real_tokens_seen = int(loaded_ckpt.get("real_tokens_seen", 0))
                logger.log(
                    f"Resume ab Step {start_step} (bisher bester Val-Loss: {best_val_loss}, "
                    f"gesehene Musik-Tokens: {real_tokens_seen:,})"
                )
            else:
                logger.log("Fine-Tune gestartet: Modellgewichte geladen, neuer Optimizer ab Step 0.")

        # Beim Resume frischen, deterministischen Song-Mix ab dem aktuellen Step ziehen
        # (verhindert, dass nach jedem Neustart dieselben ersten Batches wiederholt werden;
        # val_sampler behält bewusst `seed + 1`, damit best.pt 100 % vergleichbar bleibt!)
        train_seed = seed if start_step == 0 else ((seed + start_step * 7919) % 2_147_483_647)
        if start_step > 0:
            random.seed(train_seed)
            np.random.seed(train_seed)
            torch.manual_seed(train_seed)
            logger.log(f"Frischer Song-Mix für Resume aktiviert (Train-Seed: {train_seed})")

        total_steps = int(run_cfg["max_steps"])
        if start_step >= total_steps:
            # Eingestellte Steps bei Resume als ZUSÄTZLICHE Steps werten (statt blind zu verwerfen)
            add_steps = max(10, int(run_cfg.get("additional_steps") or total_steps))
            total_steps = start_step + add_steps
            run_cfg["max_steps"] = total_steps
            _atomic_write_json(cfg_path, run_cfg)
            logger.log(
                f"Hinweis: Eingestellte Steps ({add_steps}) <= aktueller Step ({start_step}) — "
                f"Ziel automatisch auf {total_steps} (+{add_steps} weitere Steps) gesetzt."
            )

        batch_size = int(run_cfg["batch_size"])
        grad_accum_steps = max(1, int(run_cfg.get("grad_accum_steps", 1)))
        pack_sequences = bool(run_cfg.get("pack_sequences", True))
        curated_boost = float(run_cfg.get("curated_boost", 2.0))
        base_lr = float(run_cfg["learning_rate"])
        min_lr = base_lr * 0.08
        warmup_steps = min(
            int(run_cfg.get("warmup_steps", min(500, max(50, total_steps // 20)))),
            max(10, total_steps // 5),
        )
        # Bei kurzem Resume (wenn globale Cosine-Kurve bereits unter 35 % von base_lr wäre)
        # sanfte Session-Cosine-Kurve nutzen, damit die Lernrate nicht sofort auf 10 % abgewürgt wird!
        use_session_resume_lr = False
        resume_start_lr = base_lr
        if start_step > 0:
            global_lr_now = compute_cosine_lr(start_step, total_steps, base_lr, warmup_steps)
            if global_lr_now < base_lr * 0.35:
                use_session_resume_lr = True
                prev_ok = (
                    saved_resume_lr
                    if (saved_resume_lr is not None and min_lr < saved_resume_lr <= base_lr)
                    else base_lr * 0.5
                )
                resume_start_lr = min(base_lr, max(prev_ok, base_lr * 0.45))
                logger.log(
                    f"Resume-LR-Schutz aktiv: sanfter Cosine-Decay {resume_start_lr:.2e} -> {min_lr:.2e} "
                    f"über {total_steps - start_step:,} verbleibende Steps (statt globalem Abfall auf {global_lr_now:.2e})."
                )

        eval_every = max(10, int(run_cfg.get("eval_every", 100)))
        save_every = max(eval_every, int(run_cfg.get("save_every", 500)))
        transpose_range = int(run_cfg.get("transpose_range", 5))

        luts = build_transpose_luts(token_to_id, transpose_range) if transpose_range > 0 else {}
        train_sampler = MidiBatchSampler(
            tokens=train_tokens,
            song_index=train_index,
            context_len=model_cfg.context_len,
            pad_id=pad_id,
            eos_id=eos_id,
            transpose_luts=luts,
            transpose_range=transpose_range,
            pack_sequences=pack_sequences,
            curated_boost=curated_boost,
            seed=train_seed,
        )
        val_sampler = MidiBatchSampler(
            tokens=val_tokens,
            song_index=val_index,
            context_len=model_cfg.context_len,
            pad_id=pad_id,
            eos_id=eos_id,
            transpose_range=0,
            pack_sequences=False,
            curated_boost=1.0,
            seed=seed + 1,
        )
        val_batches = val_sampler.build_fixed_val_batches(batch_size=min(batch_size, 12), max_batches=16)

        eff_batch = batch_size * grad_accum_steps
        eff_tok_per_step = eff_batch * model_cfg.context_len
        est_epochs = (total_steps * eff_tok_per_step) / float(train_tokens_total)

        logger.log(
            f"Starte Training „{run_cfg['run_name']}“ | Gerät: {device} "
            f"({'bf16' if use_bf16 else 'fp32'}) | Parameter: {param_count:,}"
            f"{' | GradCkpt AN' if use_grad_ckpt else ''}"
        )
        logger.log(
            f"Snapshot: {snapshot_dir.name} ({len(train_index):,} Train / {len(val_index):,} Val | "
            f"{train_tokens_total:,} Train-Tokens) | Context: {model_cfg.context_len}"
        )
        if val_sampler.last_val_type_counts:
            mix_str = ", ".join(
                f"{k.replace('TYPE_', '')}={v}" for k, v in val_sampler.last_val_type_counts.items()
            )
            logger.log(
                f"Val-Mix ({sum(val_sampler.last_val_type_counts.values())} Fenster, token-gewichtet): {mix_str}"
            )
        logger.log(
            f"Batch: {batch_size} × Accum {grad_accum_steps} = {eff_batch} Seq/Step "
            f"({eff_tok_per_step:,} Slots/Step) | Packing: {'AN' if pack_sequences else 'AUS'} | "
            f"Steps: {start_step} -> {total_steps} (~{est_epochs:.2f} Epochen) | LR: {base_lr:.1e} | "
            f"Warmup: {warmup_steps} | Pitch-Aug: ±{transpose_range}"
        )

        status.update(
            {
                "state": "running",
                "step": start_step,
                "total_steps": total_steps,
                "best_val_loss": best_val_loss,
                "real_tokens_seen": real_tokens_seen,
                "epochs_seen": round(real_tokens_seen / float(train_tokens_total), 4),
                "param_count": param_count,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "precision": "bf16" if use_bf16 else "fp32",
                "updated_at": _utc_now(),
            }
        )
        _atomic_write_json(status_path, status)

        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
        t_run_start = time.time()
        t_window_start = time.time()
        window_real_tokens = 0
        window_total_slots = 0
        recent_losses: list[float] = []
        stopped_by_user = False

        if start_step == 0 and val_batches:
            init_val = evaluate_val_loss(model, val_batches, device, use_bf16, pad_id=pad_id)
            if init_val is not None:
                logger.log(f"Step 0 (Startpunkt vor dem Lernen) | Val-Loss: {init_val:.4f}")
                _append_jsonl(
                    metrics_path,
                    {
                        "step": 0,
                        "train_loss": round(init_val, 4),
                        "val_loss": round(init_val, 4),
                        "lr": round(base_lr, 7),
                        "tokens_per_sec": 0.0,
                        "epochs_seen": 0.0,
                        "timestamp": _utc_now(),
                    },
                )

        model.train()
        current_step = start_step
        skipped_nan_steps = 0

        for step in range(start_step + 1, total_steps + 1):
            if stop_signal.exists():
                stopped_by_user = True
                logger.log(f"Stop-Signal erkannt bei Step {current_step} — speichere Checkpoint…")
                break

            if use_session_resume_lr:
                lr = compute_session_resume_lr(step - 1, start_step, total_steps, resume_start_lr, min_lr)
            else:
                lr = compute_cosine_lr(step - 1, total_steps, base_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_real_tokens = 0
            step_total_slots = 0
            non_finite_batch = False

            for _micro in range(grad_accum_steps):
                x, y = train_sampler.sample_train_batch(batch_size)
                step_real_tokens += int((y != pad_id).sum().item())
                step_total_slots += int(y.numel())
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    _, loss = model(x, y)

                assert loss is not None
                if not torch.isfinite(loss):
                    non_finite_batch = True
                    break
                scaled_loss = loss / float(grad_accum_steps)
                scaled_loss.backward()
                accum_loss += float(loss.item()) / float(grad_accum_steps)

            if non_finite_batch:
                skipped_nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                logger.log(f"Warnung: Nicht-endlicher Loss bei Step {step} übersprungen (Gesamt: {skipped_nan_steps}).")
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            recent_losses.append(accum_loss)
            if len(recent_losses) > 20:
                recent_losses.pop(0)

            real_tokens_seen += step_real_tokens
            window_real_tokens += step_real_tokens
            window_total_slots += step_total_slots
            current_step = step

            is_log_step = (step % 10 == 0) or (step == start_step + 1) or (step == total_steps)
            is_eval_step = (step % eval_every == 0) or (step == total_steps)
            is_save_step = (step % save_every == 0) or (step == total_steps)

            if is_log_step or is_eval_step:
                now = time.time()
                dt = max(1e-3, now - t_window_start)
                tok_s = window_real_tokens / dt
                fill_pct = 100.0 * window_real_tokens / max(1, window_total_slots)
                t_window_start = now
                window_real_tokens = 0
                window_total_slots = 0

                smooth_train = sum(recent_losses) / len(recent_losses)
                epochs_seen = real_tokens_seen / float(train_tokens_total)
                val_loss: float | None = None

                if is_eval_step:
                    val_loss = evaluate_val_loss(model, val_batches, device, use_bf16, pad_id=pad_id)
                    if val_loss is not None and (best_val_loss is None or val_loss < best_val_loss):
                        best_val_loss = val_loss
                        save_checkpoint(
                            run_dir / "best.pt",
                            model,
                            optimizer,
                            step,
                            best_val_loss,
                            real_tokens_seen,
                            run_cfg,
                            vocab_payload,
                        )
                        logger.log(
                            f"Step {step:5d}/{total_steps} (Ep {epochs_seen:.2f}) | Train: {smooth_train:.4f} | "
                            f"Val: {val_loss:.4f} [BEST] | Füllgrad: {fill_pct:.0f}% | {tok_s:,.0f} Tok/s"
                        )
                    else:
                        val_str = f"{val_loss:.4f}" if val_loss is not None else "-"
                        logger.log(
                            f"Step {step:5d}/{total_steps} (Ep {epochs_seen:.2f}) | Train: {smooth_train:.4f} | "
                            f"Val: {val_str} | LR: {lr:.2e} | Füllgrad: {fill_pct:.0f}% | {tok_s:,.0f} Tok/s"
                        )

                elapsed = now - t_run_start
                steps_done_session = max(1, step - start_step)
                steps_left = max(0, total_steps - step)
                eta = (elapsed / steps_done_session) * steps_left

                metric_row = {
                    "step": step,
                    "train_loss": round(smooth_train, 4),
                    "val_loss": round(val_loss, 4) if val_loss is not None else None,
                    "lr": round(lr, 7),
                    "tokens_per_sec": round(tok_s, 1),
                    "epochs_seen": round(epochs_seen, 4),
                    "timestamp": _utc_now(),
                }
                _append_jsonl(metrics_path, metric_row)

                status.update(
                    {
                        "state": "running",
                        "step": step,
                        "total_steps": total_steps,
                        "train_loss": round(smooth_train, 4),
                        "val_loss": round(val_loss, 4) if val_loss is not None else status.get("val_loss"),
                        "best_val_loss": round(best_val_loss, 4) if best_val_loss is not None else None,
                        "lr": lr,
                        "tokens_per_sec": round(tok_s, 1),
                        "real_tokens_seen": real_tokens_seen,
                        "epochs_seen": round(epochs_seen, 4),
                        "fill_ratio_pct": round(fill_pct, 1),
                        "elapsed_sec": round(elapsed, 1),
                        "eta_sec": round(eta, 1),
                        "updated_at": _utc_now(),
                    }
                )
                _atomic_write_json(status_path, status)

            if is_save_step:
                save_checkpoint(
                    run_dir / "latest.pt",
                    model,
                    optimizer,
                    step,
                    best_val_loss,
                    real_tokens_seen,
                    run_cfg,
                    vocab_payload,
                )

        save_checkpoint(
            run_dir / "latest.pt",
            model,
            optimizer,
            current_step,
            best_val_loss,
            real_tokens_seen,
            run_cfg,
            vocab_payload,
        )
        if not (run_dir / "best.pt").exists():
            save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                current_step,
                best_val_loss,
                real_tokens_seen,
                run_cfg,
                vocab_payload,
            )

        if stop_signal.exists():
            try:
                stop_signal.unlink()
            except OSError:
                pass

        final_state = "stopped" if stopped_by_user else "completed"
        status.update(
            {
                "state": final_state,
                "step": current_step,
                "real_tokens_seen": real_tokens_seen,
                "epochs_seen": round(real_tokens_seen / float(train_tokens_total), 4),
                "elapsed_sec": round(time.time() - t_run_start, 1),
                "eta_sec": 0.0,
                "updated_at": _utc_now(),
            }
        )
        _atomic_write_json(status_path, status)
        logger.log(
            f"Training beendet ({final_state}) bei Step {current_step}/{total_steps} "
            f"({status['epochs_seen']:.2f} Epochen · {real_tokens_seen:,} echte Musik-Tokens). "
            f"Checkpoints liegen in: {run_dir}"
        )

    except Exception as exc:
        tb = traceback.format_exc()
        logger.log(f"FEHLER im Training: {exc}\n{tb}")
        status.update(
            {
                "state": "failed",
                "error": str(exc),
                "updated_at": _utc_now(),
            }
        )
        _atomic_write_json(status_path, status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Auftakt-AI-MIDI PyTorch Training Worker v2")
    parser.add_argument("--run-dir", required=True, help="Pfad zum Run-Ordner unter models/<run_name>")
    args = parser.parse_args()
    run_training(Path(args.run_dir))


if __name__ == "__main__":
    main()
