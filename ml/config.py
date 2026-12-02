"""Konfiguration & Pfadverwaltung für das lokale MIDI-Sorter ML-Backend."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
STATE_FILE = ML_DIR / ".ui_state.json"

DEFAULT_PROJECT_ROOT = r"X:\AI-FINETUNING\Auftakt-AI-MIDI"
DEFAULT_RAW_DATASET_DIR = r"X:\AI-FINETUNING\Auftakt-AI-MIDI\datasets\raw\OWN-COMPOSITIONS"
DEFAULT_LIBRARY_DATASET_DIR = r"X:\AI-FINETUNING\Auftakt-AI-MIDI\datasets\raw\LIBRARY-MIDI"


@dataclass
class WorkspaceConfig:
    project_root: str = DEFAULT_PROJECT_ROOT
    raw_dataset_dir: str = DEFAULT_RAW_DATASET_DIR

    @property
    def own_dataset_dir(self) -> Path:
        return Path(self.project_root) / "datasets" / "raw" / "OWN-COMPOSITIONS"

    @property
    def library_dataset_dir(self) -> Path:
        return Path(self.project_root) / "datasets" / "raw" / "LIBRARY-MIDI"

    @property
    def tokenized_dir(self) -> Path:
        return Path(self.project_root) / "datasets" / "tokenized"

    @property
    def models_dir(self) -> Path:
        return Path(self.project_root) / "models"

    @property
    def training_dir(self) -> Path:
        return Path(self.project_root) / "training"

    @property
    def evaluation_dir(self) -> Path:
        return Path(self.project_root) / "evaluation"


def load_workspace_config() -> WorkspaceConfig:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return WorkspaceConfig(
                project_root=str(data.get("project_root") or DEFAULT_PROJECT_ROOT),
                raw_dataset_dir=str(data.get("raw_dataset_dir") or DEFAULT_RAW_DATASET_DIR),
            )
        except Exception:
            pass
    return WorkspaceConfig()


def save_workspace_config(cfg: WorkspaceConfig) -> WorkspaceConfig:
    STATE_FILE.write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return cfg
