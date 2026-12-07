"""Run the AR/PIL detector on one aligned HMI magnetogram."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np
import yaml
from astropy.io import fits

from ar_tracker.detection import DETECTOR_ROOT, detector_executable


def validate_detector_installation(
    detector_root: Path = DETECTOR_ROOT,
    parameter_overrides: dict[str, bool | int | float | str] | None = None,
) -> dict[str, Any]:
    """Validate shared detector prerequisites before scheduling observations.

    Parameters
    ----------
    detector_root : pathlib.Path
        Detector directory containing config.yaml and build/ar_detect.
        Defaults to the detector bundled with ar_tracker.
    parameter_overrides : dict, optional
        Overrides restricted to names present in the detector configuration.

    Returns
    -------
    dict
        Parsed configuration with overrides applied to its parameters.

    Raises
    ------
    OSError
        A required file is missing, unreadable, or not executable.
    ValueError
        The configuration is invalid or an override name is unknown.
    """
    detection = detector_root.resolve()
    executable = detector_executable(detection)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(
            f"AR/PIL detector is missing or not executable: {executable}. "
            "Build src/ar_tracker/detection or select the correct --detector-root."
        )
    path = detection / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing AR/PIL detector configuration: {path}. Restore the configuration "
            "used for your detections or select the correct --detector-root."
        )
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid AR/PIL detector YAML in {path}: {error}") from error
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("parameters"), dict)
        or not config["parameters"]
    ):
        raise ValueError(
            f"AR/PIL detector configuration must contain a nonempty parameters mapping: {path}"
        )
    overrides = parameter_overrides or {}
    unknown = overrides.keys() - config["parameters"].keys()
    if unknown:
        raise ValueError(f"Unknown AR/PIL detector parameters: {sorted(unknown)}")
    config["parameters"].update(overrides)
    return config


def generate_detection_mask(
    magnetogram: Path,
    output_path: Path,
    *,
    detector_root: Path = DETECTOR_ROOT,
    parameter_overrides: dict[str, bool | int | float | str] | None = None,
) -> Path:
    """Generate AR and PIL masks with the compiled C++ detector.

    Parameters
    ----------
    magnetogram : pathlib.Path
        FITS HMI line-of-sight field in Gauss, on the vector-channel grid.
    output_path : pathlib.Path
        Destination HDF5 file. An existing file is replaced after success.
    detector_root : pathlib.Path
        Detector directory containing ``config.yaml`` and the built
        ``build/ar_detect`` executable. Defaults to the bundled detector.
    parameter_overrides : dict, optional
        Explicit changes to parameters from the detector configuration. Pixel
        sizes may need adjustment for reduced-resolution dummy images.

    Returns
    -------
    pathlib.Path
        HDF5 file containing ``union_with_intersect`` and ``intersection``
        on the unchanged input grid, plus source and parameter provenance.

    Notes
    -----
    The detector requires a compressed image extension and a date-directory
    layout. Both are staged in a temporary directory along with a private
    configuration. Nonfinite pixels become zero before detection, preventing
    off-disk NaNs from satisfying both polarity comparisons.
    No resizing, flipping, or changes to the detector sources are performed.
    """
    magnetogram = magnetogram.resolve()
    output_path = output_path.resolve()
    executable = detector_executable(detector_root)
    if output_path == magnetogram:
        raise ValueError("The mask output must differ from the input FITS.")

    config = validate_detector_installation(detector_root, parameter_overrides)
    parameters = config["parameters"]

    with fits.open(magnetogram, memmap=False) as hdus:
        hdu = next(hdu for hdu in hdus if hdu.data is not None)
        data = np.asarray(hdu.data, dtype=np.float32)
        header = hdu.header.copy()
    if data.ndim != 2:
        raise ValueError(f"AR/PIL detector requires a 2-D plane; got {data.shape}.")
    nonfinite = ~np.isfinite(data)
    data = np.where(nonfinite, 0, data)

    with TemporaryDirectory(prefix="detector-mask-") as directory:
        work = Path(directory)
        input_dir = work / "input/frame"
        input_dir.mkdir(parents=True)
        staged_input = input_dir / "frame.magnetogram.fits"
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.CompImageHDU(
                    data=data,
                    header=header,
                    compression_type="GZIP_1",
                    quantize_level=0,
                ),
            ]
        ).writeto(staged_input)
        config["directories"] = {
            "data_dir": f"{work / 'input'}/",
            "output_dir": f"{work / 'output'}/",
            "log_dir": f"{work / 'logs'}/",
        }
        (work / "config.yaml").write_text(yaml.safe_dump(config))
        result = subprocess.run(
            [str(executable), "frame"],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        generated = work / "output/frame/frame.magnetogram.h5"
        if result.returncode != 0 or not generated.is_file():
            raise RuntimeError(
                f"AR/PIL detector failed (exit {result.returncode}):\n"
                f"{result.stdout}\n{result.stderr}"
            )
        with h5py.File(generated, "r+") as mask_file:
            for key in ("union_with_intersect", "intersection"):
                mask = mask_file[key][()]
                if mask.shape != data.shape or not np.isin(mask, (0, 1)).all():
                    raise ValueError(
                        f"AR/PIL detector returned an invalid {key} raster."
                    )
            native_parameters = {
                row["key"].decode(): row["value"].decode()
                for row in mask_file["parameters"][()]
            }
            geometry = {
                key: float(native_parameters[key])
                for key in ("disk_cx", "disk_cy", "disk_r_px")
            }
            mask_file.attrs["geometry_json"] = json.dumps(geometry)
            mask_file.attrs["mask_source"] = "C++ AR/PIL detector"
            mask_file.attrs["input_path"] = str(magnetogram)
            mask_file.attrs["input_sha256"] = hashlib.sha256(
                magnetogram.read_bytes()
            ).hexdigest()
            mask_file.attrs["detector_sha256"] = hashlib.sha256(
                executable.read_bytes()
            ).hexdigest()
            mask_file.attrs["parameters_json"] = json.dumps(parameters, sort_keys=True)
            mask_file.attrs["nonfinite_pixels_zeroed"] = int(nonfinite.sum())
            mask_file.attrs["input_synthetic"] = bool(header.get("SYNTHET", False))
            mask_file.attrs["input_date_obs"] = str(header.get("DATE-OBS", ""))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(generated, output_path)
    return output_path
