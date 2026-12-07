"""Native AR/PIL detector sources and their package-relative location."""

from pathlib import Path

DETECTOR_ROOT = Path(__file__).resolve().parent


def detector_executable(root: Path = DETECTOR_ROOT) -> Path:
    """Locate the compiled detector inside its source directory."""
    return root.resolve() / "build/ar_detect"
