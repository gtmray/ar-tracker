"""Unit-explicit adapters for SunPy's solar rotation models."""

from typing import Literal

import astropy.units as u
import numpy as np
from sunpy.sun.constants import sidereal_rotation_rate
from sunpy.sun.models import differential_rotation

CARRINGTON_DEG_PER_DAY = sidereal_rotation_rate.to_value(u.deg / u.day)
CARRINGTON_SYNODIC_DEG_PER_DAY = differential_rotation(
    1 * u.day, 0 * u.deg, model="rigid", frame_time="synodic"
).to_value(u.deg)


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
    rotations, including backward propagation and far-side visibility checks.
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


def carrington_rate(latitude_deg: np.ndarray | float) -> np.ndarray | float:
    """Return Howard sidereal rotation relative to Carrington, in deg/day."""
    return howard_rate(latitude_deg, frame_time="sidereal") - CARRINGTON_DEG_PER_DAY
