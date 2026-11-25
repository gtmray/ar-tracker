"""Measured image calibration with SunPy heliographic coordinates and WCS."""

from dataclasses import dataclass
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import celestial_frame_to_wcs
from sunpy.coordinates import HeliographicStonyhurst, Helioprojective
from sunpy.coordinates.utils import get_heliocentric_angle


@dataclass(frozen=True)
class DiskGrid:
    """Calibrate a SunPy heliographic SIN projection to the measured disk.

    Notes
    -----
    SIN is the orthographic projection used by visible tracking. WCS handles
    the spherical projection and observer latitude; SunPy supplies the solar
    coordinate frame. The fields retain the existing cached geometry schema.
    Longitude is observer-relative, with the disk center at longitude zero.
    These static coordinates do not introduce an observer ephemeris.
    """

    cx: float
    cy: float
    radius_px: float
    radius_mm: float
    b0_rad: float
    orientation: np.ndarray

    @classmethod
    def from_header(cls, header: fits.Header, measured: dict[str, float]) -> "DiskGrid":
        """Read processed-grid orientation while retaining measured disk pointing."""
        scales = np.abs([header["CDELT1"], header["CDELT2"]])
        if (
            not np.isfinite(scales).all()
            or np.any(scales <= 0)
            or not np.isclose(*scales, rtol=1e-5)
        ):
            raise ValueError("AR extraction requires square angular pixels.")
        pointing = header.copy()
        if "CTYPE1" in header:
            if not str(header["CTYPE1"]).startswith("HPLN") or not str(
                header.get("CTYPE2", "")
            ).startswith("HPLT"):
                raise ValueError("Expected helioprojective west/north axes.")
        else:
            pointing["CTYPE1"] = "HPLN-TAN"
            pointing["CTYPE2"] = "HPLT-TAN"
        matrix = WCS(pointing, naxis=2).pixel_scale_matrix
        orientation = matrix / np.linalg.norm(matrix[:, 0])
        if not np.allclose(orientation.T @ orientation, np.eye(2), atol=1e-5):
            raise ValueError("Sheared image grids are not supported.")
        b0 = header.get("HGLT_OBS", header.get("CRLT_OBS"))
        if b0 is None:
            raise ValueError("Missing observer latitude HGLT_OBS/CRLT_OBS.")
        values = [
            measured["disk_cx"],
            measured["disk_cy"],
            measured["disk_r_px"],
            float(header.get("RSUN_REF", 6.957e8)) / 1e6,
            float(b0),
        ]
        if not np.isfinite(values).all() or min(values[2:4]) <= 0:
            raise ValueError("Invalid solar disk geometry.")
        if abs(values[4]) > 90:
            raise ValueError("Observer latitude must be within [-90, 90] degrees.")
        return cls(*values[:4], np.deg2rad(values[4]), orientation)

    @cached_property
    def coordinate_frame(self) -> HeliographicStonyhurst:
        """Return the SunPy frame carrying the calibrated photospheric radius."""
        return HeliographicStonyhurst(rsun=self.radius_mm * u.Mm)

    @cached_property
    def wcs(self) -> WCS:
        """Return the orthographic WCS on the native, zero-based pixel grid."""
        wcs = celestial_frame_to_wcs(self.coordinate_frame, projection="SIN")
        wcs.wcs.crpix = [self.cx + 1, self.cy + 1]
        wcs.wcs.crval = [0, np.rad2deg(self.b0_rad)]
        wcs.wcs.cdelt = np.full(2, np.rad2deg(1 / self.radius_px))
        wcs.wcs.pc = self.orientation
        wcs.wcs.lonpole = 180
        wcs.wcs.set()
        return wcs

    def pixel_to_world(self, x: np.ndarray | float, y: np.ndarray | float) -> SkyCoord:
        """Return SunPy heliographic coordinates; limb/off-disk points are NaN."""
        x, y = np.broadcast_arrays(x, y)
        inside = np.hypot(x - self.cx, y - self.cy) < self.radius_px
        return self.wcs.pixel_to_world(
            np.where(inside, x, np.nan), np.where(inside, y, np.nan)
        )

    def world_to_pixel(self, coordinates: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
        """Project SunPy coordinates; the invisible hemisphere returns NaN."""
        return self.wcs.world_to_pixel(coordinates)

    def surface_coordinates(
        self,
        x: np.ndarray,
        y: np.ndarray,
        distance_m: float,
        radius_m: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return finite-distance surface coordinates using a calibrated TAN WCS.

        Returns
        -------
        latitude, longitude : numpy.ndarray
            Heliographic latitude and observer-relative longitude in degrees.
        mu : numpy.ndarray
            Cosine of SunPy's heliocentric angle. Limb/off-disk samples are NaN.

        Notes
        -----
        The tangent-plane scale places the photospheric limb at the measured
        disk radius. This retains the processed image calibration rather than
        using potentially stale FITS reference pixels and angular scales.
        """
        if (
            not np.isfinite([distance_m, radius_m]).all()
            or radius_m <= 0
            or distance_m <= radius_m
        ):
            raise ValueError("Observer must lie outside the solar photosphere.")
        observer = HeliographicStonyhurst(
            0 * u.deg,
            self.b0_rad * u.rad,
            distance_m * u.m,
            rsun=radius_m * u.m,
        )
        frame = Helioprojective(observer=observer, rsun=radius_m * u.m)
        wcs = celestial_frame_to_wcs(frame, projection="TAN")
        wcs.wcs.cunit = ["deg", "deg"]
        wcs.wcs.crpix = [self.cx + 1, self.cy + 1]
        tangent_radius = 1 / np.sqrt((distance_m / radius_m) ** 2 - 1)
        wcs.wcs.cdelt = np.full(2, np.rad2deg(tangent_radius / self.radius_px))
        wcs.wcs.pc = self.orientation
        x, y = np.broadcast_arrays(x, y)
        valid = np.hypot(x - self.cx, y - self.cy) < self.radius_px
        coordinates = SkyCoord(wcs.pixel_to_world(x[valid], y[valid]).make_3d())
        surface = coordinates.transform_to(HeliographicStonyhurst(rsun=radius_m * u.m))
        latitude = np.full(x.shape, np.nan)
        longitude = np.full(x.shape, np.nan)
        mu = np.full(x.shape, np.nan)
        latitude[valid] = surface.lat.to_value(u.deg)
        longitude[valid] = surface.lon.to_value(u.deg)
        mu[valid] = np.cos(get_heliocentric_angle(coordinates)).to_value(u.one)
        return latitude, longitude, mu
