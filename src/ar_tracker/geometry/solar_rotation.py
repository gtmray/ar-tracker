"""Unit-explicit adapters for SunPy's solar rotation models."""

from typing import Literal

import astropy.units as u
import numpy as np
from sunpy.sun.models import differential_rotation


def howard_rate(
    latitude_deg: np.ndarray | float,
    *,
    frame_time: Literal["sidereal", "synodic"],
) -> np.ndarray | float:
    """Return the Howard rotation rate in degrees per day using SunPy.

    Notes
    -----
    Evaluate one positive day because SunPy returns a wrapped Longitude.
    Multiplying this rate by elapsed days preserves signed motion and full
    rotations so long gaps cannot wrap into visible-disk matches.
    The synodic option uses SunPy's mean Earth orbital correction.
    """
    if frame_time not in {"sidereal", "synodic"}:
        raise ValueError("frame_time must be 'sidereal' or 'synodic'.")
    return differential_rotation(
        1 * u.day,
        np.asarray(latitude_deg) * u.deg,
        model="howard",
        frame_time=frame_time,
    ).to_value(u.deg)
