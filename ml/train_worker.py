"""Eigenständiger PyTorch-Trainings-Worker für Auftakt-AI-MIDI.

Läuft als sauber isolierter Subprozess (gestartet vom FastAPI-Backend oder direkt
im Terminal), trainiert auf der RTX 5090 mit bf16 + Cosine-LR + Pitch-Augmentation
und schreibt laufend Status, Metriken (`metrics.jsonl`) sowie `best.pt` / `latest.pt`.

Beispiel zum direkten Starten im Terminal:
  python -m ml.train_worker --run-dir "X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\models\\mmx_mini_run1"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    # Fallback unter Windows bei kurzzeitigem Poller-/AV-Lock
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
    - `DRUM_*`, `VOICE_*`, `BAR`, `POS_*`, `VEL_*`, `DUR_*`, `GENRE_*`, `MOOD_*` bleiben unverändert!
    """
    vocab_size = len(token_to_id)
    luts: dict[int, np.ndarray] = {}

    for shift in range(-max_shift, max_shift + 1):
        lut = np.arange(vocab_size, dtype=np.int64)
        if shift != 0:
            # Melodische Pitches verschieben
            for p in range(128):
                src = token_to_id.get(f"PITCH_{p}")
                if src is not None:
                    shifted_p = max(0, min(127, p + shift))
                    dst = token_to_id.get(f"PITCH_{shifted_p}", src)
                    lut[src] = dst

            # Tonart-Tokens synchron mitverschieben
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
# Takt-ausgerichtetes Window-Sampling mit Conditioning-Kopfzeile
# ---------------------------------------------------------------------------


class MidiBatchSampler:
    """Zieht Trainings-Batches aus `.npy` + `*_index.json`, immer an BAR-Grenzen ausgerichtet."""

    def __init__(
        self,
        tokens: np.ndarray,
        song_index: list[dict[str, Any]],
        context_len: int,
        pad_id: int,
        transpose_luts: dict[int, np.ndarray] | None = None,
        transpose_range: int = 0,
        seed: int = 42,
    ):
        self.tokens = tokens
        self.songs = [s for s in song_index if s.get("token_count", 0) > 8]
        self.context_len = context_len
        self.pad_id = pad_id
        self.transpose_luts = transpose_luts or {}
        self.transpose_range = max(0, int(transpose_range))
        self.rng = random.Random(seed)

        # Sanfte Gewichtung nach sqrt(Takte): lange Orchesterstücke kommen häufiger dran,
        # ohne kürzere Beats zu verdrängen
        weights = [math.sqrt(max(1, int(s.get("bar_count") or 1))) for s in self.songs]
        total_w = sum(weights) or 1.0
        self.probs = [w / total_w for w in weights]

    def _extract_window(self, song: dict[str, Any], bar_pick_idx: int | None = None) -> np.ndarray:
        seq_len = self.context_len + 1
        start_abs = int(song["start"])
        end_abs = int(song["end"])
        header_ids = song.get("header_ids") or []
        bar_offsets = song.get("bar_offsets") or []
        header_len = len(header_ids)

        body_budget = max(16, seq_len - header_len)

        if bar_offsets:
            if bar_pick_idx is None:
                # 20% Chance direkt ab Song-Anfang (Intro lernen), 80% ab zufälligem Takt
                if self.rng.random() < 0.20:
                    chosen_rel = int(bar_offsets[0])
                else:
                    chosen_rel = int(self.rng.choice(bar_offsets))
            else:
                chosen_rel = int(bar_offsets[bar_pick_idx % len(bar_offsets)])
            # Falls direkt vor BAR ein SECTION-Token liegt, dieses mitnehmen
            if chosen_rel > header_len:
                pass
            abs_pos = start_abs + chosen_rel
        else:
            abs_pos = start_abs + header_len

        body_slice = self.tokens[abs_pos : min(end_abs, abs_pos + body_budget)]

        out = np.full(seq_len, self.pad_id, dtype=np.int64)
        if header_len > 0:
            h_len = min(header_len, seq_len)
            out[:h_len] = header_ids[:h_len]
        else:
            h_len = 0

        copy_len = min(len(body_slice), seq_len - h_len)
        if copy_len > 0:
            out[h_len : h_len + copy_len] = body_slice[:copy_len]
        return out

    def sample_train_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        chosen_songs = self.rng.choices(self.songs, weights=self.probs, k=batch_size)
        batch_np = np.empty((batch_size, self.context_len + 1), dtype=np.int64)

        for i, song in enumerate(chosen_songs):
            win = self._extract_window(song)
            if self.transpose_range > 0 and self.transpose_luts:
                shift = self.rng.randint(-self.transpose_range, self.transpose_range)
                if shift != 0 and shift in self.transpose_luts:
                    win = self.transpose_luts[shift][win]
            batch_np[i] = win

        x = torch.from_numpy(batch_np[:, :-1].copy())
        y = torch.from_numpy(batch_np[:, 1:].copy())
        return x, y

    def build_fixed_val_batches(self, batch_size: int, max_batches: int = 16) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Erstellt feste, reproduzierbare Validierungs-Fenster (ohne Transponierung)."""
        if not self.songs:
            return []
        windows: list[np.ndarray] = []
        target_windows = batch_size * max_batches
        per_song = max(1, math.ceil(target_windows / len(self.songs)))

        for song in self.songs:
            bar_offsets = song.get("bar_offsets") or [0]
            step = max(1, len(bar_offsets) // per_song)
            for k in range(0, len(bar_offsets), step):
                windows.append(self._extract_window(song, bar_pick_idx=k))
                if len(windows) >= target_windows:
                    break
            if len(windows) >= target_windows:
                break

        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(0, len(windows), batch_size):
            chunk = np.stack(windows[i : i + batch_size], axis=0)
            batches.append(
                (
                    torch.from_numpy(chunk[:, :-1].copy()),
                    torch.from_numpy(chunk[:, 1:].copy()),
                )
            )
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


@torch.no_grad()
def evaluate_val_loss(
    model: MidiTransformer,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    use_bf16: bool,
) -> float | None:
    if not val_batches:
        return None
    model.eval()
    losses: list[float] = []
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    for x, y in val_batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses) if losses else None


def save_checkpoint(
    path: Path,
    model: MidiTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float | None,
    run_cfg: dict[str, Any],
    vocab_payload: dict[str, Any],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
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

        train_tokens = np.load(snapshot_dir / "train.npy")
        val_tokens = np.load(snapshot_dir / "val.npy")
        train_index = json.loads((snapshot_dir / "train_index.json").read_text(encoding="utf-8"))
        val_index = json.loads((snapshot_dir / "val_index.json").read_text(encoding="utf-8"))

        if len(train_index) == 0:
            raise ValueError("Train-Split enthält keine Songs.")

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
            # Architektur zwingend vom Checkpoint übernehmen
            model_cfg = ModelConfig.from_dict(loaded_ckpt["model_config"])
            run_cfg["n_layer"] = model_cfg.n_layer
            run_cfg["n_head"] = model_cfg.n_head
            run_cfg["d_model"] = model_cfg.d_model
            run_cfg["context_len"] = model_cfg.context_len
            _atomic_write_json(cfg_path, run_cfg)

        model = MidiTransformer(model_cfg).to(device)
        param_count = model.count_parameters()

        # Weight Decay nur auf 2D+ Gewichte (nicht auf RMSNorm)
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

        if loaded_ckpt is not None:
            model.load_state_dict(loaded_ckpt["model_state_dict"])
            if resume_mode == "resume":
                if "optimizer_state_dict" in loaded_ckpt:
                    optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
                start_step = int(loaded_ckpt.get("step", 0))
                best_val_loss = loaded_ckpt.get("best_val_loss")
                logger.log(f"Resume ab Step {start_step} (bisher bester Val-Loss: {best_val_loss})")
            else:
                logger.log("Fine-Tune gestartet: Modellgewichte geladen, neuer Optimizer ab Step 0.")

        total_steps = int(run_cfg["max_steps"])
        if start_step >= total_steps:
            total_steps = start_step + int(run_cfg.get("additional_steps", 500))
            run_cfg["max_steps"] = total_steps
            _atomic_write_json(cfg_path, run_cfg)

        batch_size = int(run_cfg["batch_size"])
        base_lr = float(run_cfg["learning_rate"])
        warmup_steps = min(int(run_cfg.get("warmup_steps", 80)), max(10, total_steps // 10))
        eval_every = max(10, int(run_cfg.get("eval_every", 50)))
        save_every = max(eval_every, int(run_cfg.get("save_every", 250)))
        transpose_range = int(run_cfg.get("transpose_range", 5))

        luts = build_transpose_luts(token_to_id, transpose_range) if transpose_range > 0 else {}
        train_sampler = MidiBatchSampler(
            tokens=train_tokens,
            song_index=train_index,
            context_len=model_cfg.context_len,
            pad_id=pad_id,
            transpose_luts=luts,
            transpose_range=transpose_range,
            seed=seed,
        )
        val_sampler = MidiBatchSampler(
            tokens=val_tokens,
            song_index=val_index,
            context_len=model_cfg.context_len,
            pad_id=pad_id,
            transpose_range=0,
            seed=seed + 1,
        )
        val_batches = val_sampler.build_fixed_val_batches(batch_size=min(batch_size, 16), max_batches=12)

        logger.log(
            f"Starte Training „{run_cfg['run_name']}“ | Gerät: {device} "
            f"({'bf16' if use_bf16 else 'fp32'}) | Parameter: {param_count:,}"
        )
        logger.log(
            f"Snapshot: {snapshot_dir.name} ({len(train_index)} Train / {len(val_index)} Val Songs) | "
            f"Context: {model_cfg.context_len} | Batch: {batch_size} | Steps: {start_step} -> {total_steps} | "
            f"Pitch-Aug: ±{transpose_range}"
        )

        status.update(
            {
                "state": "running",
                "step": start_step,
                "total_steps": total_steps,
                "best_val_loss": best_val_loss,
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
        window_tokens = 0
        recent_losses: list[float] = []
        stopped_by_user = False

        # Initialer Val-Loss bei Step 0 für sauberen Kurvenstart
        if start_step == 0 and val_batches:
            init_val = evaluate_val_loss(model, val_batches, device, use_bf16)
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
                        "timestamp": _utc_now(),
                    },
                )

        model.train()
        current_step = start_step

        for step in range(start_step + 1, total_steps + 1):
            if stop_signal.exists():
                stopped_by_user = True
                logger.log(f"Stop-Signal erkannt bei Step {current_step} — speichere Checkpoint…")
                break

            lr = compute_cosine_lr(step - 1, total_steps, base_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x, y = train_sampler.sample_train_batch(batch_size)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                _, loss = model(x, y)

            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_val = float(loss.item())
            recent_losses.append(loss_val)
            if len(recent_losses) > 20:
                recent_losses.pop(0)

            window_tokens += int(x.numel())
            current_step = step

            is_log_step = (step % 10 == 0) or (step == start_step + 1) or (step == total_steps)
            is_eval_step = (step % eval_every == 0) or (step == total_steps)
            is_save_step = (step % save_every == 0) or (step == total_steps)

            if is_log_step or is_eval_step:
                now = time.time()
                dt = max(1e-3, now - t_window_start)
                tok_s = window_tokens / dt
                t_window_start = now
                window_tokens = 0

                smooth_train = sum(recent_losses) / len(recent_losses)
                val_loss: float | None = None

                if is_eval_step:
                    val_loss = evaluate_val_loss(model, val_batches, device, use_bf16)
                    if val_loss is not None and (best_val_loss is None or val_loss < best_val_loss):
                        best_val_loss = val_loss
                        save_checkpoint(
                            run_dir / "best.pt",
                            model,
                            optimizer,
                            step,
                            best_val_loss,
                            run_cfg,
                            vocab_payload,
                        )
                        logger.log(
                            f"Step {step:5d}/{total_steps} | Train: {smooth_train:.4f} | "
                            f"Val: {val_loss:.4f} [BEST] Neues best.pt gespeichert! | {tok_s:,.0f} Tok/s"
                        )
                    else:
                        val_str = f"{val_loss:.4f}" if val_loss is not None else "-"
                        logger.log(
                            f"Step {step:5d}/{total_steps} | Train: {smooth_train:.4f} | "
                            f"Val: {val_str} | LR: {lr:.2e} | {tok_s:,.0f} Tok/s"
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
                    run_cfg,
                    vocab_payload,
                )

        # Am Ende (oder bei sauberem Stopp) immer latest.pt sichern
        save_checkpoint(
            run_dir / "latest.pt",
            model,
            optimizer,
            current_step,
            best_val_loss,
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
                "elapsed_sec": round(time.time() - t_run_start, 1),
                "eta_sec": 0.0,
                "updated_at": _utc_now(),
            }
        )
        _atomic_write_json(status_path, status)
        logger.log(
            f"Training beendet ({final_state}) bei Step {current_step}/{total_steps}. "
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
    parser = argparse.ArgumentParser(description="Auftakt-AI-MIDI PyTorch Training Worker")
    parser.add_argument("--run-dir", required=True, help="Pfad zum Run-Ordner unter models/<run_name>")
    args = parser.parse_args()
    run_training(Path(args.run_dir))


if __name__ == "__main__":
    main()
