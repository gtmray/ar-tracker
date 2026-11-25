"""Read cached tracking frames and magnetogram metadata."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_metadata(path: Path) -> dict[str, Any]:
    """Read LOS metadata without loading the magnetogram plane."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def read_frame(tracking: Path, timestamp: str) -> dict[str, Any]:
    """Read the compressed polygon frame for a scheduled timestamp."""
    stamp = pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M")
    return json.loads(
        gzip.decompress((tracking / "frames" / f"{stamp}.json.gz").read_bytes())
    )
