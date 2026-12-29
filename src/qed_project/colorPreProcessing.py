"""2D color image preprocessing and quantum edge detection runner.

Connects any ImageSource yielding 2D frames to the NEQR quantum edge detector
via either per-channel RGB-OR or Rec. 709 luminance projection.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from typing import Literal

import numpy as np
from PIL import Image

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

    size: tuple[int, int] = (16, 16)  # (height, width), each must be a power of 2
    num_intensity_bits: int = 2
    threshold: int = 0
    color_mode: ColorMode = "rgb_or"
    backend_mode: BackendMode = "axis_separated"
    shots: int = 16384
    min_counts: int = 1
    seed: int | None = 42


@dataclass(frozen=True)
class ColorEdgeResult:
    """Container holding the input frame, quantized view, and detected edges."""

    frame: ImageFrame
    resized_image: np.ndarray
    quantized_channels: dict[str, np.ndarray]
    channel_edges: dict[str, np.ndarray]
    combined_edges: np.ndarray
    reference_edges: np.ndarray


def _validate_power_of_two_size(size: tuple[int, int]) -> None:
    height, width = size
    for dim_name, dim in (("height", height), ("width", width)):
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(f"{dim_name} must be a power of 2 (>= 2), got {dim}.")


def resize_2d_frame(frame: ImageFrame, size: tuple[int, int]) -> np.ndarray:
    """Resize a 2D grayscale or RGB/RGBA ImageFrame to (height, width)."""
    if frame.is_3d:
        raise NotImplementedError(
            f"Frame {frame.source_id!r} has 3D layout {frame.layout!r}; "
            "use a 3D pipeline or slice it into 2D frames first."
        )
    _validate_power_of_two_size(size)
    height, width = size

    arr = np.asarray(frame.data)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]  # Drop alpha channel

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr)
    # Pillow expects (width, height)
    resized = pil_img.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def quantize_uint8(channel: np.ndarray, num_bits: int) -> np.ndarray:
    """Quantize an 8-bit array in [0, 255] into equal-width bins [0, 2^q - 1]."""
    if num_bits < 1 or num_bits > 8:
        raise ValueError(f"num_bits must be in [1, 8], got {num_bits}.")
    levels = 1 << num_bits
    return np.clip(
        np.floor(channel.astype(float) * levels / 256.0), 0, levels - 1
    ).astype(int)


def _run_single_channel(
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


def run_color_edge_detection(
    frame: ImageFrame,
    config: ColorEdgeConfig = ColorEdgeConfig(),
) -> ColorEdgeResult:
    """Run quantum edge detection on a single 2D color or grayscale ImageFrame."""
    resized = resize_2d_frame(frame, config.size)

    if resized.ndim == 2:
        channels = {"gray": quantize_uint8(resized, config.num_intensity_bits)}
    elif config.color_mode == "luminance":
        # Rec. 709 luminance projection
        luma = (
            0.2126 * resized[:, :, 0]
            + 0.7152 * resized[:, :, 1]
            + 0.0722 * resized[:, :, 2]
        )
        channels = {"luminance": quantize_uint8(luma, config.num_intensity_bits)}
    elif config.color_mode == "rgb_or":
        channels = {
            "R": quantize_uint8(resized[:, :, 0], config.num_intensity_bits),
            "G": quantize_uint8(resized[:, :, 1], config.num_intensity_bits),
            "B": quantize_uint8(resized[:, :, 2], config.num_intensity_bits),
        }
    else:
        raise ValueError(f"Unknown color_mode: {config.color_mode!r}")

    channel_edges: dict[str, np.ndarray] = {}
    combined = np.zeros(config.size, dtype=int)
    reference = np.zeros(config.size, dtype=int)

    for idx, (name, q_img) in enumerate(channels.items()):
        q_edges = _run_single_channel(q_img, config, seed_offset=idx * 10)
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