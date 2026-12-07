"""Native AR/PIL detector sources and their package-relative location."""

import os
from pathlib import Path

DETECTOR_ROOT = Path(__file__).resolve().parent


def detector_executable(root: Path = DETECTOR_ROOT) -> Path:
    """Locate the detector, allowing an explicitly selected existing binary."""
    override = os.environ.get("AR_TRACKING_DETECTOR_BINARY")
    if override:
        return Path(override).expanduser().resolve()
    return root.resolve() / "build/ar_detect"
