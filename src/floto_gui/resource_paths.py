"""Access to static resources bundled with the application."""

import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = PACKAGE_ROOT / "resources"


def resource_path(relative_path: str | os.PathLike[str]) -> str:
    """Return an absolute path to a bundled application resource."""
    bundle_root = getattr(sys, "_MEIPASS", None)
    root = (
        Path(bundle_root) / "floto_gui" / "resources" if bundle_root else RESOURCE_ROOT
    )
    return str(root / relative_path)
