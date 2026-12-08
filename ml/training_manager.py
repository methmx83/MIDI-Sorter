"""Prozess- & Experiment-Verwaltung für das lokale PyTorch-Training + GPU-Telemetrie."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, load_workspace_config
from .model import MODEL_PRESETS


def sanitize_run_name(raw_name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name.strip())
    clean = clean.strip("._-")
    if not clean:
        raise ValueError("Bitte einen gültigen Run-Namen angeben (z. B. mmx_mini_run1).")
    return clean[:64]


def get_gpu_telemetry() -> dict[str, Any]:
    """Liest Live-Daten der NVIDIA GPU per nvidia-smi (ohne VRAM im Server-Prozess zu belegen)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False}

        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return {"available": False}

        def _f(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        mem_used_mb = _f(parts[1]) or 0.0
        mem_total_mb = _f(parts[2]) or 1.0
        return {
            "available": True,
            "name": parts[0],
            "memory_used_gb": round(mem_used_mb / 1024.0, 2),
            "memory_total_gb": round(mem_total_mb / 1024.0, 1),
            "memory_percent": round((mem_used_mb / mem_total_mb) * 100.0, 1),
            "utilization_percent": int(round(_f(parts[3]) or 0.0)),
            "temperature_c": int(round(_f(parts[4]) or 0.0)),
            "power_w": round(_f(parts[5]) or 0.0, 1),
        }
    except Exception:
        return {"available": False}


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_metrics(path: Path, max_points: int = 500) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    if len(rows) <= max_points:
        return rows
    # Gleichmäßig ausdünnen, dabei immer alle Val-Loss-Punkte & letzten Punkt behalten
    stride = max(1, len(rows) // max_points)
    out = [r for i, r in enumerate(rows) if i % stride == 0 or r.get("val_loss") is not None or i == len(rows) - 1]
    return out


def _read_tail_log(path: Path, max_lines: int = 80) -> list[str]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except Exception:
        return []


class TrainingManager:
    """Verwaltet genau einen aktiven lokalen PyTorch-Trainings-Subprozess."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._active_run_dir: Path | None = None

    def _is_process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start_run(
        self,
        *,
        run_name: str,
        snapshot_name: str,
        preset: str = "mini",
        context_len: int = 1024,
        batch_size: int = 16,
        grad_accum_steps: int = 1,
        pack_sequences: bool = True,
        curated_boost: float = 2.0,
        max_steps: int = 1500,
        learning_rate: float = 3e-4,
        transpose_range: int = 5,
        eval_every: int = 50,
        save_every: int = 250,
        resume_checkpoint: str | None = None,
        resume_mode: str = "resume",
        seed: int = 42,
    ) -> dict[str, Any]:
        if self._is_process_alive():
            raise RuntimeError("Es läuft bereits ein Training. Bitte zuerst stoppen.")

        cfg = load_workspace_config()
        clean_run = sanitize_run_name(run_name)

        snapshot_dir = cfg.tokenized_dir / snapshot_name
        if not (snapshot_dir / "train.npy").exists() or not (snapshot_dir / "vocab.json").exists():
            raise FileNotFoundError(
                f"Snapshot „{snapshot_name}“ nicht gefunden oder unvollständig unter {snapshot_dir}"
            )

        preset_info = MODEL_PRESETS.get(preset, MODEL_PRESETS["mini"])
        run_dir = cfg.models_dir / clean_run
        run_dir.mkdir(parents=True, exist_ok=True)

        # Altes Stop-Signal aufräumen (falls gleicher Run-Ordner wiederverwendet wird)
        stop_sig = run_dir / "stop.signal"
        if stop_sig.exists():
            stop_sig.unlink()

        eff_max_steps = max(10, min(500_000, int(max_steps)))
        run_config: dict[str, Any] = {
            "run_name": clean_run,
            "snapshot_name": snapshot_name,
            "snapshot_dir": str(snapshot_dir),
            "preset": preset,
            "n_layer": int(preset_info["n_layer"]),
            "n_head": int(preset_info["n_head"]),
            "d_model": int(preset_info["d_model"]),
            "dropout": float(preset_info["dropout"]),
            "context_len": max(128, min(4096, int(context_len))),
            "batch_size": max(1, min(128, int(batch_size))),
            "grad_accum_steps": max(1, min(32, int(grad_accum_steps))),
            "pack_sequences": bool(pack_sequences),
            "curated_boost": max(1.0, min(5.0, float(curated_boost))),
            "max_steps": eff_max_steps,
            "learning_rate": float(learning_rate),
            "weight_decay": 0.05,
            "warmup_steps": min(500, max(20, eff_max_steps // 20)),
            "transpose_range": max(0, min(6, int(transpose_range))),
            "eval_every": max(10, min(2000, int(eval_every))),
            "save_every": max(25, min(5000, int(save_every))),
            "resume_checkpoint": resume_checkpoint or None,
            "resume_mode": resume_mode if resume_mode in ("resume", "finetune") else "resume",
            "seed": int(seed),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        (run_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Falls komplett neuer Run im selben Ordner ohne Resume: alte metrics.jsonl zurücksetzen
        if not resume_checkpoint and (run_dir / "metrics.jsonl").exists():
            (run_dir / "metrics.jsonl").unlink()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(REPO_ROOT)

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        self._proc = subprocess.Popen(
            [sys.executable, "-m", "ml.train_worker", "--run-dir", str(run_dir)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=creationflags,
        )
        self._active_run_dir = run_dir

        return {
            "started": True,
            "run_name": clean_run,
            "run_dir": str(run_dir),
            "pid": self._proc.pid,
            "config": run_config,
        }

    def stop_run(self, force: bool = False) -> dict[str, Any]:
        if not self._is_process_alive() or self._active_run_dir is None:
            return {"stopping": False, "message": "Kein aktives Training."}

        if force and self._proc is not None:
            self._proc.terminate()
            return {"stopping": True, "forced": True, "message": "Trainingsprozess beendet."}

        (self._active_run_dir / "stop.signal").write_text("stop", encoding="utf-8")
        return {
            "stopping": True,
            "forced": False,
            "message": "Stop-Signal gesendet — aktueller Step wird beendet und Checkpoint gespeichert.",
        }

    def get_active_status(self) -> dict[str, Any]:
        alive = self._is_process_alive()
        run_dir = self._active_run_dir

        if run_dir is None or not run_dir.exists():
            return {
                "is_running": False,
                "active_run_name": None,
                "status": None,
                "config": None,
                "metrics": [],
                "logs": [],
            }

        status = _read_json_safe(run_dir / "status.json")
        config = _read_json_safe(run_dir / "run_config.json")
        # Falls Prozess abgestürzt ist, ohne Status zu updaten
        if not alive and status and status.get("state") in ("starting", "running"):
            rc = self._proc.poll() if self._proc else -1
            status["state"] = "failed" if rc not in (0, None) else "completed"
            if rc not in (0, None) and not status.get("error"):
                status["error"] = f"Prozess unerwartet beendet (Exit-Code {rc})."

        return {
            "is_running": alive,
            "active_run_name": run_dir.name,
            "status": status,
            "config": config,
            "metrics": _read_metrics(run_dir / "metrics.jsonl"),
            "logs": _read_tail_log(run_dir / "train.log", 60),
        }

    def list_runs(self) -> list[dict[str, Any]]:
        cfg = load_workspace_config()
        models_dir = cfg.models_dir
        if not models_dir.exists():
            return []

        alive = self._is_process_alive()
        active_name = self._active_run_dir.name if (alive and self._active_run_dir) else None
        runs: list[dict[str, Any]] = []

        for child in sorted(models_dir.iterdir()):
            if not child.is_dir():
                continue
            run_cfg = _read_json_safe(child / "run_config.json")
            if not run_cfg:
                continue
            status = _read_json_safe(child / "status.json") or {}
            # Prüfen ob alter Status noch "running" sagt, obwohl Prozess gar nicht mehr lebt
            if status.get("state") in ("running", "starting") and child.name != active_name:
                status["state"] = "stopped"

            best_pt = child / "best.pt"
            latest_pt = child / "latest.pt"
            checkpoints: list[dict[str, Any]] = []
            for label, p in (("best", best_pt), ("latest", latest_pt)):
                if p.exists():
                    st = p.stat()
                    checkpoints.append(
                        {
                            "kind": label,
                            "filename": p.name,
                            "path": str(p),
                            "size_bytes": st.st_size,
                            "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                        }
                    )

            runs.append(
                {
                    "run_name": child.name,
                    "run_dir": str(child),
                    "is_active": child.name == active_name,
                    "config": run_cfg,
                    "status": status,
                    "checkpoints": checkpoints,
                }
            )

        runs.sort(
            key=lambda r: str(
                r["status"].get("updated_at") or r["config"].get("created_at") or ""
            ),
            reverse=True,
        )
        return runs

    def get_run_detail(self, run_name: str) -> dict[str, Any]:
        clean = sanitize_run_name(run_name)
        cfg = load_workspace_config()
        run_dir = (cfg.models_dir / clean).resolve()
        if cfg.models_dir.resolve() not in run_dir.parents or not run_dir.exists():
            raise FileNotFoundError(f"Run „{clean}“ nicht gefunden.")

        run_cfg = _read_json_safe(run_dir / "run_config.json") or {}
        status = _read_json_safe(run_dir / "status.json") or {}
        alive = self._is_process_alive() and self._active_run_dir and self._active_run_dir.name == clean
        if status.get("state") in ("running", "starting") and not alive:
            status["state"] = "stopped"

        checkpoints = []
        for label in ("best", "latest"):
            p = run_dir / f"{label}.pt"
            if p.exists():
                st = p.stat()
                checkpoints.append(
                    {
                        "kind": label,
                        "filename": p.name,
                        "path": str(p),
                        "size_bytes": st.st_size,
                        "updated_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    }
                )

        return {
            "run_name": clean,
            "run_dir": str(run_dir),
            "is_active": bool(alive),
            "config": run_cfg,
            "status": status,
            "checkpoints": checkpoints,
            "metrics": _read_metrics(run_dir / "metrics.jsonl"),
            "logs": _read_tail_log(run_dir / "train.log", 120),
        }

    def delete_run(self, run_name: str) -> bool:
        clean = sanitize_run_name(run_name)
        if self._is_process_alive() and self._active_run_dir and self._active_run_dir.name == clean:
            raise RuntimeError("Ein laufendes Training kann nicht gelöscht werden. Bitte zuerst stoppen.")
        cfg = load_workspace_config()
        root = cfg.models_dir.resolve()
        target = (root / clean).resolve()
        if root not in target.parents or not target.exists():
            return False
        shutil.rmtree(target)
        if self._active_run_dir and self._active_run_dir.resolve() == target:
            self._active_run_dir = None
        return True


TRAINING_MANAGER = TrainingManager()
