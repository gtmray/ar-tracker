"""Lossless, pickle-free NumPy storage for native-grid AR mask polygons."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import click
import numpy as np
import shapely
from shapely.geometry import mapping, shape


def save_frame_vectors(path: Path, record: dict) -> None:
    """Save component IDs, packed WKB polygons, and frame metadata atomically.

    Parameters
    ----------
    path : pathlib.Path
        Destination with an ``.npz`` suffix.
    record : dict
        Existing frame record containing GeoJSON ``features``. All other
        fields, including image shape, geometry, and provenance, are retained.

    Notes
    -----
    WKB preserves holes, disconnected polygon parts, and exact pixel edges.
    Variable-length geometries share one uint8 buffer with int64 offsets;
    no object arrays or pickle are needed to read the archive.
    """
    if path.suffix != ".npz":
        raise ValueError("Vector archive destination must end in .npz.")
    features = record["features"]
    encoded = [shapely.to_wkb(shape(item["geometry"])) for item in features]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(value) for value in encoded], dtype=np.int64)
    metadata = {key: value for key, value in record.items() if key != "features"}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(
        temporary,
        format_version=np.array(1, dtype=np.uint8),
        component_ids=np.array(
            [item["component_id"] for item in features], dtype=np.int64
        ),
        wkb=np.frombuffer(b"".join(encoded), dtype=np.uint8),
        wkb_offsets=offsets,
        metadata=np.array(json.dumps(metadata)),
    )
    temporary.replace(path)


def load_frame_vectors(path: Path) -> dict:
    """Restore a frame record from a compressed vector archive without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["format_version"]) != 1:
            raise ValueError(f"Unsupported vector archive version: {path}")
        component_ids = archive["component_ids"]
        offsets = archive["wkb_offsets"]
        packed = archive["wkb"]
        if (
            offsets.ndim != 1
            or component_ids.ndim != 1
            or packed.ndim != 1
            or packed.dtype != np.uint8
            or not np.issubdtype(offsets.dtype, np.integer)
            or len(offsets) != len(component_ids) + 1
            or offsets[0] != 0
            or offsets[-1] != len(packed)
            or np.any(np.diff(offsets) <= 0)
        ):
            raise ValueError(f"Invalid packed polygon offsets: {path}")
        record = json.loads(str(archive["metadata"]))
        record["features"] = [
            dict(
                component_id=int(component_id),
                geometry=mapping(shapely.from_wkb(packed[start:end].tobytes())),
            )
            for component_id, start, end in zip(
                component_ids, offsets[:-1], offsets[1:]
            )
        ]
    return record


@click.command()
@click.option(
    "--root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("notebooks/artifacts"),
    show_default=True,
    help="Recursively export frames/*.json.gz below this directory.",
)
def main(root: Path) -> None:
    """Export cached vector masks to NPZ without rerunning detection."""
    sources = sorted(root.rglob("frames/*.json.gz"))
    original_bytes = exported_bytes = 0
    destinations: set[Path] = set()
    for source in sources:
        destination = source.with_name(source.name.removesuffix(".json.gz") + ".npz")
        if destination.resolve() in destinations:
            continue
        record = json.loads(gzip.decompress(source.read_bytes()))
        save_frame_vectors(destination, record)
        destinations.add(destination.resolve())
        original_bytes += source.stat().st_size
        exported_bytes += destination.stat().st_size
    click.echo(f"Exported {len(destinations)} vector frames below {root}.")
    click.echo(f"JSON.gz: {original_bytes:,} bytes; NPZ: {exported_bytes:,} bytes.")


if __name__ == "__main__":
    main()
