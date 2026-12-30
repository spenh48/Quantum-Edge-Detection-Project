"""2D color image preprocessing and quantum edge detection runner.

Connects any ImageSource yielding 2D frames to the NEQR quantum edge detector
via single-pass or overlapping-tile execution, supporting per-channel RGB-OR
and Rec. 709 luminance projection.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

from qed_project.imageSources import ImageFrame, ImageSource
from qed_project.pipeline import (
    classical_reference_edges,
    run_axis_separated_edge_detection,
    run_quantum_edge_detection,
)

ColorMode = Literal["rgb_or", "luminance"]
BackendMode = Literal["axis_separated", "unified"]


@dataclass(frozen=True)
class ColorEdgeConfig:
    """Configuration for preprocessing and running 2D quantum edge detection."""

    size: tuple[int, int] = (16, 16)
    num_intensity_bits: int = 2
    threshold: int = 0
    color_mode: ColorMode = "rgb_or"
    backend_mode: BackendMode = "axis_separated"
    shots: int = 16384
    min_counts: int = 1
    seed: int | None = 42
    contrast_stretch: bool = True
    tile_size: int | None = None      # Set e.g. 16 to tile larger images seamlessly
    skip_flat_tiles: bool = True      # Exact shortcut: skip tiles with max - min <= T
    blur_radius: float = 0.0

@dataclass(frozen=True)
class ColorEdgeResult:
    """Container holding the input frame, quantized view, and detected edges."""

    frame: ImageFrame
    resized_image: np.ndarray
    quantized_channels: dict[str, np.ndarray]
    channel_edges: dict[str, np.ndarray]
    combined_edges: np.ndarray
    reference_edges: np.ndarray


def _validate_power_of_two(name: str, dim: int) -> None:
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 (>= 2), got {dim}.")


def resize_2d_frame(
    frame: ImageFrame,
    size: tuple[int, int],
    require_power_of_two: bool = True,
    blur_radius: float = 0.0,
) -> np.ndarray:
    """Resize a 2D grayscale or RGB/RGBA ImageFrame to (height, width)."""
    if frame.is_3d:
        raise NotImplementedError(
            f"Frame {frame.source_id!r} has 3D layout {frame.layout!r}; "
            "use a 3D pipeline or slice it into 2D frames first."
        )
    height, width = size
    if require_power_of_two:
        _validate_power_of_two("height", height)
        _validate_power_of_two("width", width)

    arr = np.asarray(frame.data)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr)
    if blur_radius > 0:
        pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    resized = pil_img.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def stretch_contrast_uint8(arr: np.ndarray) -> np.ndarray:
    """Stretch dynamic range globally to [0, 255] while preserving color balance."""
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return arr.copy()
    scaled = (arr.astype(float) - lo) * (255.0 / (hi - lo))
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def quantize_uint8(channel: np.ndarray, num_bits: int) -> np.ndarray:
    """Quantize an 8-bit array in [0, 255] into equal-width bins [0, 2^q - 1]."""
    if num_bits < 1 or num_bits > 8:
        raise ValueError(f"num_bits must be in [1, 8], got {num_bits}.")
    levels = 1 << num_bits
    return np.clip(
        np.floor(channel.astype(float) * levels / 256.0), 0, levels - 1
    ).astype(int)


def _extract_channels(
    resized: np.ndarray,
    config: ColorEdgeConfig,
) -> dict[str, np.ndarray]:
    work = stretch_contrast_uint8(resized) if config.contrast_stretch else resized
    if work.ndim == 2:
        return {"gray": quantize_uint8(work, config.num_intensity_bits)}
    if config.color_mode == "luminance":
        luma = (
            0.2126 * work[:, :, 0]
            + 0.7152 * work[:, :, 1]
            + 0.0722 * work[:, :, 2]
        )
        return {"luminance": quantize_uint8(luma, config.num_intensity_bits)}
    if config.color_mode == "rgb_or":
        return {
            "R": quantize_uint8(work[:, :, 0], config.num_intensity_bits),
            "G": quantize_uint8(work[:, :, 1], config.num_intensity_bits),
            "B": quantize_uint8(work[:, :, 2], config.num_intensity_bits),
        }
    raise ValueError(f"Unknown color_mode: {config.color_mode!r}")


def _run_quantum_patch(
    quantized: np.ndarray,
    config: ColorEdgeConfig,
    seed_offset: int,
) -> np.ndarray:
    seed = None if config.seed is None else config.seed + seed_offset
    if config.backend_mode == "axis_separated":
        edges, _, _ = run_axis_separated_edge_detection(
            quantized,
            threshold=config.threshold,
            num_intensity_bits=config.num_intensity_bits,
            shots=config.shots,
            min_counts=config.min_counts,
            seed=seed,
        )
        return edges
    if config.backend_mode == "unified":
        edges, _, _ = run_quantum_edge_detection(
            quantized,
            threshold=config.threshold,
            num_intensity_bits=config.num_intensity_bits,
            shots=config.shots,
            min_counts=config.min_counts,
            seed=seed,
        )
        return edges
    raise ValueError(f"Unknown backend_mode: {config.backend_mode!r}")


def classical_noncyclic_reference_edges(image: np.ndarray, threshold: int) -> np.ndarray:
    """Classical darker-pixel reference without cyclic border wrap-around."""
    arr = np.asarray(image, dtype=int)
    height, width = arr.shape
    edges = np.zeros_like(arr)

    for y in range(height):
        for x in range(width - 1):
            cur, right = int(arr[y, x]), int(arr[y, x + 1])
            if abs(right - cur) > threshold:
                if cur > right:
                    edges[y, x + 1] = 1
                else:
                    edges[y, x] = 1

    for y in range(height - 1):
        for x in range(width):
            cur, down = int(arr[y, x]), int(arr[y + 1, x])
            if abs(down - cur) > threshold:
                if cur > down:
                    edges[y + 1, x] = 1
                else:
                    edges[y, x] = 1

    return edges


def _run_tiled_channel(
    quantized: np.ndarray,
    tile_size: int,
    config: ColorEdgeConfig,
    seed_base: int,
) -> np.ndarray:
    """Slide overlapping T x T quantum tiles across a 2D channel, discarding 1-px seams."""
    _validate_power_of_two("tile_size", tile_size)
    if tile_size < 4:
        raise ValueError(f"tile_size must be >= 4 for overlap trimming, got {tile_size}.")

    height, width = quantized.shape
    inner = tile_size - 2
    n_tiles_y = math.ceil(height / inner)
    n_tiles_x = math.ceil(width / inner)

    pad_h = n_tiles_y * inner + 2
    pad_w = n_tiles_x * inner + 2
    padded = np.pad(
        quantized,
        ((1, pad_h - height - 1), (1, pad_w - width - 1)),
        mode="edge",
    )
    stitched = np.zeros((n_tiles_y * inner, n_tiles_x * inner), dtype=int)

    tile_idx = 0
    for ty in range(n_tiles_y):
        for tx in range(n_tiles_x):
            y0, x0 = ty * inner, tx * inner
            patch = padded[y0 : y0 + tile_size, x0 : x0 + tile_size]

            # Exact mathematical shortcut: a patch cannot contain |Delta I| > T
            if config.skip_flat_tiles and int(patch.max()) - int(patch.min()) <= config.threshold:
                tile_idx += 1
                continue

            patch_edges = _run_quantum_patch(patch, config, seed_offset=seed_base + tile_idx)
            stitched[y0 : y0 + inner, x0 : x0 + inner] = patch_edges[1:-1, 1:-1]
            tile_idx += 1

    return stitched[:height, :width]


def run_color_edge_detection(
    frame: ImageFrame,
    config: ColorEdgeConfig = ColorEdgeConfig(),
) -> ColorEdgeResult:
    """Run quantum edge detection on a single 2D color or grayscale ImageFrame."""
    tiled = config.tile_size is not None
    resized = resize_2d_frame(
        frame,
        config.size,
        require_power_of_two=not tiled,
        blur_radius=config.blur_radius,
    )
    channels = _extract_channels(resized, config)

    channel_edges: dict[str, np.ndarray] = {}
    combined = np.zeros(config.size, dtype=int)
    reference = np.zeros(config.size, dtype=int)

    for idx, (name, q_img) in enumerate(channels.items()):
        if tiled:
            assert config.tile_size is not None
            q_edges = _run_tiled_channel(
                q_img, config.tile_size, config, seed_base=idx * 1000
            )
            ref_edges = classical_noncyclic_reference_edges(
                q_img, threshold=config.threshold
            )
        else:
            q_edges = _run_quantum_patch(q_img, config, seed_offset=idx * 10)
            ref_edges = classical_reference_edges(q_img, threshold=config.threshold)

        channel_edges[name] = q_edges
        combined = np.bitwise_or(combined, q_edges)
        reference = np.bitwise_or(reference, ref_edges)

    return ColorEdgeResult(
        frame=frame,
        resized_image=resized,
        quantized_channels=channels,
        channel_edges=channel_edges,
        combined_edges=combined,
        reference_edges=reference,
    )


def process_source(
    source: ImageSource,
    config: ColorEdgeConfig = ColorEdgeConfig(),
    max_frames: int | None = None,
) -> Iterator[ColorEdgeResult]:
    """Run quantum edge detection lazily across frames from any ImageSource."""
    frame_stream = (
        source.frames() if max_frames is None else islice(source.frames(), max_frames)
    )
    for frame in frame_stream:
        yield run_color_edge_detection(frame, config)