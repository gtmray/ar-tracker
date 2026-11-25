"""Exact-record HMI continuum downloads and registration for visual review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode, urljoin
from urllib.request import urlopen

import click
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import affine_transform

from ar_tracker.catalogs.harp_validation import registration, tai_time
from ar_tracker.catalogs.independent_review import example_frames, read_table
from ar_tracker.data.tracking_io import read_frame, read_metadata

SERIES = "hmi.Ic_720s"
POINTING = (
    "CTYPE1,CTYPE2,CUNIT1,CUNIT2,CRVAL1,CRVAL2,CRPIX1,CRPIX2,CDELT1,CDELT2,CROTA2"
)


def fetch_continuum(
    tracking: Path,
    timestamp: str,
    cache: Path,
    *,
    offline: bool = True,
    base_url: str = "http://jsoc.stanford.edu",
) -> tuple[np.ndarray, dict]:
    """Return a registered continuum image with exact-slot provenance.

    Parameters
    ----------
    tracking : pathlib.Path
        Polygon tracking run containing LOS metadata and measured geometry.
    timestamp : str
        Scheduled timestamp, used to locate the source HMI TAI record.
    cache : pathlib.Path
        Destination for original FITS files and record metadata.
    offline : bool, optional
        Require existing original files. Never substitute a nearby exposure.
    base_url : str, optional
        JSOC host used to query and download the definitive continuum series.

    Returns
    -------
    image : numpy.ndarray
        Continuum intensity on the magnetogram's processed grid.
    provenance : dict
        Source record, timing difference, query URL, and FITS checksum.
    """
    stamp = pd.Timestamp(timestamp).strftime("%Y%m%d_%H%M")
    metadata = read_metadata(tracking / "los" / f"{stamp}.npz")
    frame = read_frame(tracking, timestamp)
    source = json.loads(metadata["meta_0"])
    t_rec = source["t_rec"]
    key = hashlib.sha256(f"{SERIES}:{t_rec}:{base_url}".encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    manifest, original = cache / f"{key}.json", cache / f"{key}.fits"
    if manifest.exists():
        record = json.loads(manifest.read_text())
    else:
        if offline:
            raise FileNotFoundError(f"Continuum not cached for {t_rec}.")
        query = urlencode(
            {
                "op": "rs_list",
                "ds": f"{SERIES}[{t_rec}]",
                "key": f"T_REC,T_OBS,QUALITY,{POINTING}",
                "seg": "continuum",
            }
        )
        url = f"{base_url.rstrip('/')}/cgi-bin/ajax/jsoc_info?{query}"
        with urlopen(url, timeout=30) as response:
            payload = json.load(response)
        if payload.get("status") != 0 or payload.get("count") != 1:
            raise ValueError(f"No unique exact-record continuum: {payload}")
        values = {item["name"]: item["values"][0] for item in payload["keywords"]}
        segment = next(
            item["values"][0]
            for item in payload["segments"]
            if item["name"] == "continuum"
        )
        if not segment or segment.lower() in {"missing", "na", "none"}:
            raise ValueError("Continuum is offline at JSOC; staging is required.")
        record = {
            "series": SERIES,
            "query_url": url,
            "keywords": values,
            "url": urljoin(base_url, segment),
        }
        manifest.write_text(json.dumps(record, indent=2))
    values = record["keywords"]
    if tai_time(values["T_REC"]) != tai_time(t_rec) or int(values["QUALITY"], 0) != 0:
        raise ValueError(
            "Continuum record/quality does not match the requested valid slot."
        )
    offset = abs(
        (tai_time(values["T_OBS"]) - tai_time(metadata["t_obs"])).to_value("sec")
    )
    if offset > 60:
        raise ValueError(
            f"Continuum observation differs from LOS by {offset:.1f} seconds."
        )
    if not original.exists():
        if offline:
            raise FileNotFoundError(f"Missing continuum FITS: {original}")
        with urlopen(record["url"], timeout=60) as response:
            content = response.read()
        temporary = original.with_suffix(".part")
        temporary.write_bytes(content)
        with fits.open(temporary) as hdus:
            if next(h for h in hdus if h.data is not None).data.shape != (4096, 4096):
                raise ValueError("Unexpected full-disk continuum dimensions.")
        temporary.replace(original)
    native = {}
    for key_name in POINTING.split(","):
        value = values[key_name]
        native[key_name.lower()] = (
            value if key_name.startswith(("CTYPE", "CUNIT")) else float(value)
        )
    registered_metadata = dict(metadata, meta_0=json.dumps(native))
    matrix, native_center, target_center = registration(
        registered_metadata, frame["geometry"]
    )
    inverse = np.linalg.inv(matrix)
    offset_xy = native_center - inverse @ target_center
    with fits.open(original) as hdus:
        plane = next(h for h in hdus if h.data is not None).data.astype(np.float32)
    image = affine_transform(
        plane,
        inverse[::-1, ::-1],
        offset_xy[::-1],
        output_shape=tuple(frame["shape"]),
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    provenance = {
        **record,
        "sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "los_offset_seconds": float(offset),
        "scheduled_timestamp": timestamp,
        "registration": "continuum pointing -> measured processed disk; bilinear intensity",
    }
    return image, provenance


def prepare_continuum(tracking: Path, *, offline: bool = True) -> pd.DataFrame:
    """Cache continuum for all displayed example slots, recording failures."""
    examples = read_table(tracking / "review/examples.csv")
    inventory = pd.read_csv(tracking / "inventory.csv").set_index("frame")
    indices = sorted(
        {
            i
            for row in examples.itertuples()
            for i in example_frames(
                row.first_frame, row.last_frame, int(inventory.index.max())
            )
        }
    )
    cache = tracking / "review/continuum"
    rows = []
    for index in indices:
        slot = inventory.loc[index]
        row = {"frame": index, "timestamp": slot.timestamp, "status": slot.status}
        if slot.status == "ok":
            try:
                image, provenance = fetch_continuum(
                    tracking, slot.timestamp, cache, offline=offline
                )
                registered = (
                    cache / f"{pd.Timestamp(slot.timestamp):%Y%m%d_%H%M}_registered.npz"
                )
                temporary = registered.with_suffix(".part.npz")
                np.savez_compressed(
                    temporary,
                    continuum=image,
                    provenance=json.dumps(provenance),
                )
                temporary.replace(registered)
                row.update(
                    status="available",
                    **{
                        k: provenance[k]
                        for k in ("url", "sha256", "los_offset_seconds")
                    },
                )
            except (OSError, ValueError, StopIteration) as error:
                row.update(status="unavailable", reason=str(error))
        rows.append(row)
        print(f"Continuum frame {index}: {row['status']}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(tracking / "review/continuum_coverage.csv", index=False)
    return table


@click.command()
@click.option("--tracking", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--offline/--online", default=True, show_default=True)
def main(tracking: Path, offline: bool) -> None:
    """Prepare original and registered HMI continuum review images."""
    prepare_continuum(tracking, offline=offline)


if __name__ == "__main__":
    main()
