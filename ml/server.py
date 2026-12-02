"""Lokaler FastAPI-Server für die Datensatz- & Trainings-Tabs im MIDI-Sorter.

Starten mit aktivierter Conda-Env (`MIDI-Sorter_env`):
  uvicorn ml.server:app --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import WorkspaceConfig, load_workspace_config, save_workspace_config
from .dataset_builder import (
    build_tokenized_snapshot,
    delete_snapshot,
    inspect_song_tokens,
    list_snapshots,
)
from .generator import (
    delete_generated_midi,
    generate_midi_from_checkpoint,
    get_generation_options,
    list_generated_midis,
    list_seed_songs,
)
from .library_builder import DATASET_BUILD_MANAGER
from .model import MODEL_PRESETS
from .scanner import scan_dataset_folder
from .tokenizer import STEPS_PER_BEAT, VOCAB_SIZE
from .training_manager import TRAINING_MANAGER, get_gpu_telemetry

app = FastAPI(title="MIDI-Sorter ML Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _detect_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": sys.version.split(" ")[0],
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 1)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Request-Modelle
# ---------------------------------------------------------------------------


class ConfigUpdateRequest(BaseModel):
    project_root: str
    raw_dataset_dir: str


class ScanRequest(BaseModel):
    raw_dataset_dir: str | None = None


class InspectTokensRequest(BaseModel):
    abs_midi_path: str
    abs_txt_path: str | None = None
    max_bars: int = Field(default=8, ge=1, le=32)
    relative_path_hint: str | None = None


class BuildDatasetRequest(BaseModel):
    snapshot_name: str = Field(default="own_40_v1")
    raw_dataset_dir: str | None = None
    scope: str = Field(default="valid")  # valid | reviewed | keep
    val_ratio: float = Field(default=0.1, ge=0.0, le=0.4)
    seed: int = Field(default=42)
    require_txt: bool = Field(default=False)
    dedupe_mode: str = Field(default="transposition")  # transposition | exact | none
    min_notes: int = Field(default=8, ge=1, le=100)


class StartTrainingRequest(BaseModel):
    run_name: str = Field(default="mmx_mini_run1")
    snapshot_name: str
    preset: str = Field(default="mini")  # mini | small | medium
    context_len: int = Field(default=1024, ge=128, le=4096)
    batch_size: int = Field(default=16, ge=1, le=128)
    max_steps: int = Field(default=1500, ge=10, le=500000)
    learning_rate: float = Field(default=3e-4, gt=0.0, le=0.05)
    transpose_range: int = Field(default=5, ge=0, le=6)
    eval_every: int = Field(default=50, ge=10, le=2000)
    save_every: int = Field(default=250, ge=25, le=5000)
    resume_checkpoint: str | None = None
    resume_mode: str = Field(default="resume")  # resume | finetune
    seed: int = Field(default=42)


class StopTrainingRequest(BaseModel):
    force: bool = False


class GenerateMidiRequest(BaseModel):
    checkpoint_path: str
    genre_token: str = Field(default="GENRE_ORCHESTRAL")
    mood_tokens: list[str] = Field(default_factory=lambda: ["MOOD_DARK", "MOOD_EPIC"])
    key_token: str = Field(default="KEY_E_MIN")
    tempo_bpm: int = Field(default=100, ge=40, le=200)
    time_signature_token: str = Field(default="TIMESIG_4_4")
    section_token: str | None = Field(default="SECTION_INTRO")
    voice_focus: str | None = Field(default=None)
    allowed_voices: list[str] | None = Field(default=None)
    play_mode: str = Field(default="poly")  # poly | mono
    min_pitch: int = Field(default=24, ge=0, le=115)
    max_pitch: int = Field(default=96, ge=12, le=127)
    scale_lock: bool = Field(default=False)
    target_bars: int = Field(default=16, ge=2, le=64)
    temperature: float = Field(default=0.95, ge=0.2, le=1.8)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)
    top_k: int = Field(default=48, ge=0, le=200)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=1.5)
    seed: int | None = None
    seed_midi_path: str | None = None
    seed_bars: int = Field(default=4, ge=1, le=16)


# ---------------------------------------------------------------------------
# Endpunkte
# ---------------------------------------------------------------------------


@app.get("/api/ml/health")
def get_health() -> dict[str, Any]:
    cfg = load_workspace_config()
    return {
        "status": "ok",
        "hardware": _detect_hardware(),
        "tokenizer": {
            "version": "remi_plus_v1",
            "vocab_size": VOCAB_SIZE,
            "steps_per_beat": STEPS_PER_BEAT,
        },
        "config": {
            "project_root": cfg.project_root,
            "raw_dataset_dir": cfg.raw_dataset_dir,
            "own_dataset_dir": str(cfg.own_dataset_dir),
            "library_dataset_dir": str(cfg.library_dataset_dir),
            "tokenized_dir": str(cfg.tokenized_dir),
            "models_dir": str(cfg.models_dir),
        },
    }


@app.get("/api/ml/config")
def get_config() -> dict[str, Any]:
    cfg = load_workspace_config()
    return {
        "project_root": cfg.project_root,
        "raw_dataset_dir": cfg.raw_dataset_dir,
        "tokenized_dir": str(cfg.tokenized_dir),
        "project_root_exists": Path(cfg.project_root).exists(),
        "raw_dataset_dir_exists": Path(cfg.raw_dataset_dir).exists(),
    }


@app.post("/api/ml/config")
def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
    cfg = save_workspace_config(
        WorkspaceConfig(
            project_root=req.project_root.strip(),
            raw_dataset_dir=req.raw_dataset_dir.strip(),
        )
    )
    return {
        "project_root": cfg.project_root,
        "raw_dataset_dir": cfg.raw_dataset_dir,
        "tokenized_dir": str(cfg.tokenized_dir),
        "project_root_exists": Path(cfg.project_root).exists(),
        "raw_dataset_dir_exists": Path(cfg.raw_dataset_dir).exists(),
    }


@app.post("/api/ml/dataset/scan")
def api_scan_dataset(req: ScanRequest) -> dict[str, Any]:
    cfg = load_workspace_config()
    target_dir = (req.raw_dataset_dir or cfg.raw_dataset_dir).strip()
    try:
        return scan_dataset_folder(target_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fehler beim Scannen: {exc}") from exc


@app.post("/api/ml/dataset/inspect-tokens")
def api_inspect_tokens(req: InspectTokensRequest) -> dict[str, Any]:
    try:
        return inspect_song_tokens(
            abs_midi_path=req.abs_midi_path,
            abs_txt_path=req.abs_txt_path,
            max_bars=req.max_bars,
            relative_path_hint=req.relative_path_hint,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tokenisierung fehlgeschlagen: {exc}") from exc


@app.post("/api/ml/dataset/build-async")
def api_build_dataset_async(req: BuildDatasetRequest) -> dict[str, Any]:
    cfg = load_workspace_config()
    target_dir = (req.raw_dataset_dir or cfg.raw_dataset_dir).strip()
    try:
        return DATASET_BUILD_MANAGER.start(
            raw_dir=target_dir,
            tokenized_root=cfg.tokenized_dir,
            snapshot_name=req.snapshot_name,
            scope=req.scope,
            val_ratio=req.val_ratio,
            seed=req.seed,
            require_txt=req.require_txt,
            dedupe_mode=req.dedupe_mode,
            min_notes=req.min_notes,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ml/dataset/build-status")
def api_build_dataset_status() -> dict[str, Any]:
    return DATASET_BUILD_MANAGER.get_status()


@app.post("/api/ml/dataset/build-cancel")
def api_build_dataset_cancel() -> dict[str, Any]:
    return DATASET_BUILD_MANAGER.cancel()


@app.post("/api/ml/dataset/build")
def api_build_dataset(req: BuildDatasetRequest) -> dict[str, Any]:
    cfg = load_workspace_config()
    target_dir = (req.raw_dataset_dir or cfg.raw_dataset_dir).strip()
    try:
        return build_tokenized_snapshot(
            raw_dir=target_dir,
            tokenized_root=cfg.tokenized_dir,
            snapshot_name=req.snapshot_name,
            scope=req.scope,
            val_ratio=req.val_ratio,
            seed=req.seed,
            require_txt=req.require_txt,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Snapshot-Erstellung fehlgeschlagen: {exc}") from exc


@app.get("/api/ml/dataset/snapshots")
def api_list_snapshots() -> dict[str, Any]:
    cfg = load_workspace_config()
    return {
        "tokenized_dir": str(cfg.tokenized_dir),
        "snapshots": list_snapshots(cfg.tokenized_dir),
    }


@app.delete("/api/ml/dataset/snapshots/{snapshot_name}")
def api_delete_snapshot(snapshot_name: str) -> dict[str, Any]:
    cfg = load_workspace_config()
    try:
        ok = delete_snapshot(cfg.tokenized_dir, snapshot_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="Snapshot nicht gefunden.")
    return {"deleted": snapshot_name}


# ---------------------------------------------------------------------------
# GPU-Telemetrie & Training (Schritt 2)
# ---------------------------------------------------------------------------


@app.get("/api/ml/gpu")
def api_get_gpu() -> dict[str, Any]:
    return get_gpu_telemetry()


@app.get("/api/ml/training/presets")
def api_training_presets() -> dict[str, Any]:
    return {"presets": MODEL_PRESETS}


@app.get("/api/ml/training/status")
def api_training_status() -> dict[str, Any]:
    return TRAINING_MANAGER.get_active_status()


@app.get("/api/ml/training/runs")
def api_list_training_runs() -> dict[str, Any]:
    cfg = load_workspace_config()
    return {
        "models_dir": str(cfg.models_dir),
        "runs": TRAINING_MANAGER.list_runs(),
    }


@app.get("/api/ml/training/runs/{run_name}")
def api_get_training_run(run_name: str) -> dict[str, Any]:
    try:
        return TRAINING_MANAGER.get_run_detail(run_name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/ml/training/start")
def api_start_training(req: StartTrainingRequest) -> dict[str, Any]:
    try:
        return TRAINING_MANAGER.start_run(
            run_name=req.run_name,
            snapshot_name=req.snapshot_name,
            preset=req.preset,
            context_len=req.context_len,
            batch_size=req.batch_size,
            max_steps=req.max_steps,
            learning_rate=req.learning_rate,
            transpose_range=req.transpose_range,
            eval_every=req.eval_every,
            save_every=req.save_every,
            resume_checkpoint=req.resume_checkpoint,
            resume_mode=req.resume_mode,
            seed=req.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training konnte nicht gestartet werden: {exc}") from exc


@app.post("/api/ml/training/stop")
def api_stop_training(req: StopTrainingRequest) -> dict[str, Any]:
    return TRAINING_MANAGER.stop_run(force=req.force)


@app.delete("/api/ml/training/runs/{run_name}")
def api_delete_training_run(run_name: str) -> dict[str, Any]:
    try:
        ok = TRAINING_MANAGER.delete_run(run_name)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="Run nicht gefunden.")
    return {"deleted": run_name}


# ---------------------------------------------------------------------------
# MIDI-Generierung & Evaluation (Schritt 3)
# ---------------------------------------------------------------------------


@app.get("/api/ml/generate/options")
def api_generate_options() -> dict[str, Any]:
    cfg = load_workspace_config()
    return {
        "evaluation_dir": str(cfg.evaluation_dir),
        "options": get_generation_options(),
        "runs": TRAINING_MANAGER.list_runs(),
        "generated": list_generated_midis(cfg.evaluation_dir),
        "seed_songs": list_seed_songs(Path(cfg.raw_dataset_dir)),
    }


@app.post("/api/ml/generate")
def api_generate_midi(req: GenerateMidiRequest) -> dict[str, Any]:
    try:
        return generate_midi_from_checkpoint(
            checkpoint_path=req.checkpoint_path,
            genre_token=req.genre_token,
            mood_tokens=req.mood_tokens,
            key_token=req.key_token,
            tempo_bpm=req.tempo_bpm,
            time_signature_token=req.time_signature_token,
            section_token=req.section_token,
            voice_focus=req.voice_focus,
            allowed_voices=req.allowed_voices,
            play_mode=req.play_mode,
            min_pitch=req.min_pitch,
            max_pitch=req.max_pitch,
            scale_lock=req.scale_lock,
            target_bars=req.target_bars,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
            seed_midi_path=req.seed_midi_path,
            seed_bars=req.seed_bars,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MIDI-Generierung fehlgeschlagen: {exc}") from exc


@app.get("/api/ml/generate/file/{filename}")
def api_get_generated_file(filename: str) -> FileResponse:
    cfg = load_workspace_config()
    root = cfg.evaluation_dir.resolve()
    safe_name = Path(filename).name
    target = (root / safe_name).resolve()
    if root not in target.parents or not target.exists() or target.suffix.lower() not in (".mid", ".midi"):
        raise HTTPException(status_code=404, detail="Generierte MIDI-Datei nicht gefunden.")
    return FileResponse(path=target, media_type="audio/midi", filename=safe_name)


@app.delete("/api/ml/generate/file/{filename}")
def api_delete_generated_file(filename: str) -> dict[str, Any]:
    cfg = load_workspace_config()
    ok = delete_generated_midi(filename, cfg.evaluation_dir)
    if not ok:
        raise HTTPException(status_code=404, detail="Datei nicht gefunden.")
    return {"deleted": filename}

