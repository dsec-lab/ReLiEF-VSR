"""ReLiEF-VSR training, restoration, and evaluation."""
import os
from pathlib import Path

ENTRY_POINT = Path(__file__).resolve().parent.parent / "run.py"


def project_root() -> Path:
    """Locate datasets, weights and run outputs independently of the working directory."""
    override = os.environ.get("RELIEF_PROJECT")
    return Path(override).expanduser().resolve() if override else ENTRY_POINT.parent.parent
