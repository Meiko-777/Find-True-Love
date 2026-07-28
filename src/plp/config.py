from __future__ import annotations

from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_E_DATA_ROOT = Path("E:/preference_learning_data")
DEFAULT_LOCAL_DATA_ROOT = WORKSPACE_ROOT / "data"
DEFAULT_OUTPUT_ROOT = WORKSPACE_ROOT / "outputs"


def default_data_root() -> Path:
    """Use E: for bulky data when available, otherwise the workspace data directory."""
    if DEFAULT_E_DATA_ROOT.drive and Path("E:/").exists():
        return DEFAULT_E_DATA_ROOT
    return DEFAULT_LOCAL_DATA_ROOT


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
