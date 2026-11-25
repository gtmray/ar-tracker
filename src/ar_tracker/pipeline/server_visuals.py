"""Headless visual exports with disk-backed previews and bounded GIF batches."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger as LOGGER

from ar_tracker.pipeline.server_config import ServerConfig


def render_animation(config: ServerConfig, key: str) -> list[Path]:
    """Save scheduled-frame PNGs and GIF chunks without retaining the full movie.

    Parameters
    ----------
    config : ServerConfig
        Render dimensions, stride, frame duration, and maximum GIF chunk size.
    key : str
        Input/configuration fingerprint isolating resumable render caches.

    Returns
    -------
    list of pathlib.Path
        Every saved preview, GIF, and the timestamp-to-frame manifest.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from PIL import Image

    from ar_tracker.pipeline.server_pipeline import write_json
    from ar_tracker.visualization.temporal_figures import draw_frame

    tracking = config.storage.output / "visible_tracking"
    visual = config.visuals
    directory = tracking / "figures" / "animation" / key[:16]
    previews = directory / "frames"
    previews.mkdir(parents=True, exist_ok=True)
    lineage = json.loads((tracking / "lineage.json").read_text())
    lookup = {node["node_id"]: node for node in lineage["nodes"]}
    inventory = pd.read_csv(tracking / "inventory.csv").set_index("frame")
    selected = list(range(0, config.sequence.count, visual.frame_stride))
    paths, records = [], []
    for number, index in enumerate(selected):
        path = previews / f"frame_{index:06d}.png"
        if not path.exists():
            fig, ax = plt.subplots(
                figsize=(visual.image_size_px / 100, visual.image_size_px / 100),
                dpi=100,
            )
            try:
                fig.subplots_adjust(left=0.03, right=0.97, bottom=0.03, top=0.80)
                draw_frame(ax, tracking, index, lookup)
                ax.set_title(
                    f"{pd.Timestamp(inventory.loc[index, 'timestamp']):%Y-%m-%d %H:%M UTC}\nA: AR hypothesis / T: component segment",
                    fontsize=max(5, min(9, visual.image_size_px / 80)),
                )
                temporary = path.with_suffix(".part.png")
                fig.savefig(temporary, dpi=100, facecolor="white")
                temporary.replace(path)
            finally:
                plt.close(fig)
        paths.append(path)
        records.append(
            {
                "frame": index,
                "timestamp": inventory.loc[index, "timestamp"],
                "status": inventory.loc[index, "status"],
                "png": str(path.relative_to(directory)),
            }
        )
        if (number + 1) % 25 == 0:
            LOGGER.info("Animation previews: {}/{}", number + 1, len(selected))
    chunks = []
    for start in range(0, len(selected), visual.gif_chunk_frames):
        stop = min(start + visual.gif_chunk_frames, len(selected))
        path = directory / f"tracks_{selected[start]:06d}_{selected[stop - 1]:06d}.gif"
        if not path.exists():
            images = []
            try:
                for preview in paths[start:stop]:
                    with Image.open(preview) as source:
                        images.append(
                            source.convert("RGB").convert(
                                "P", palette=Image.Palette.ADAPTIVE
                            )
                        )
                temporary = path.with_suffix(".part.gif")
                images[0].save(
                    temporary,
                    save_all=True,
                    append_images=images[1:],
                    duration=visual.duration_ms,
                    loop=0,
                    optimize=False,
                )
                temporary.replace(path)
            finally:
                for image in images:
                    image.close()
        paths.append(path)
        chunks.append(
            {
                "file": path.name,
                "first_frame": selected[start],
                "last_frame": selected[stop - 1],
                "frames": stop - start,
            }
        )
        LOGGER.info("Saved animation: {}", path)
    manifest = directory / "animation_manifest.json"
    write_json(
        manifest,
        {
            "input_key": key,
            "scheduled_frames": config.sequence.count,
            "rendered_frames": len(selected),
            "stride": visual.frame_stride,
            "duration_ms": visual.duration_ms,
            "image_size_px": visual.image_size_px,
            "chunks": chunks,
            "frames": records,
        },
    )
    return [*paths, manifest]


def render_outputs(config: ServerConfig, key: str) -> list[Path]:
    """Save notebook static diagnostics, exhaustive HTML reviews, and animation."""
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from ar_tracker.recurrence.recurrence_review import build_review_galleries, render_sequence_diagnostics
    from ar_tracker.pipeline.server_pipeline import write_json
    from ar_tracker.visualization.temporal_figures import render_figures

    root = config.storage.output
    association = root / "association"
    outputs = []
    if config.visuals.static_figures:
        outputs.extend(render_figures(root / "visible_tracking", animate=False))
        passages = pd.read_csv(association / "passages.csv")
        if not passages.empty:
            outputs.extend(
                render_sequence_diagnostics(
                    association, cadence_minutes=config.sequence.cadence_minutes
                )
            )
    if config.visuals.review_html:
        build_review_galleries(
            association, static_images=config.visuals.review_static_images
        )
    if config.visuals.static_figures or config.visuals.review_html:
        outputs.extend(
            path for path in (association / "review").rglob("*") if path.is_file()
        )
    if config.visuals.animation:
        outputs.extend(render_animation(config, key))
    manifest = root / "visuals_manifest.json"
    outputs = sorted(set(outputs))
    write_json(
        manifest,
        {"input_key": key, "files": [str(path.relative_to(root)) for path in outputs]},
    )
    return [*outputs, manifest]
