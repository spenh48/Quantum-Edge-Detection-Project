"""3D volumetric preprocessing, overlapping quantum tiling, and 3D baselines.

Connects any 3D ImageSource (layout='DHW') to pipeline3d.py for high-resolution,
high-bit-depth volumetric quantum edge detection without cyclic tile seams.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from time import perf_counter

import numpy as np
from qiskit_aer import AerSimulator
from scipy.ndimage import gaussian_filter, sobel, zoom

from qed_project.imageSources import ImageFrame, ImageSource
from qed_project.pipeline3d import (
    Axis3D,
    classical_reference_edges_3d,
    run_3d_axis_separated_edge_detection,
)


@dataclass(frozen=True)
class VolumeEdgeConfig:
    """Configuration for preprocessing and running 3D quantum edge detection."""

    size: tuple[int, int, int] | None = (18, 18, 18)  # None keeps native shape
    tile_size: int | tuple[int, int, int] | None = 8  # Overlapping T x T x T tiles
    num_intensity_bits: int = 4                       # 4->16, 5->32, 6->64, 8->256 levels
    threshold: int = 2
    shots: int = 16384
    min_counts: int = 1
    compressed: bool = True
    seed: int | None = 42
    contrast_stretch: bool = True
    stretch_percentiles: tuple[float, float] = (1.0, 99.0)
    smooth_sigma: float = 0.0                         # Optional 3D Gaussian pre-smooth
    skip_flat_tiles: bool = True                      # Exact per-axis shortcut
    verbose: bool = True


@dataclass(frozen=True)
class VolumeEdgeResult:
    """Container holding preprocessed 3D volume, quantum edges, and telemetry."""

    frame: ImageFrame
    resized_volume: np.ndarray
    quantized_volume: np.ndarray
    edges: np.ndarray
    reference_edges: np.ndarray
    tiles_total: int
    tiles_executed: int
    axis_circuits_run: int
    elapsed_s: float


def _validate_power_of_two(name: str, dim: int) -> None:
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 (>= 2), got {dim}.")


def _normalize_tile_size(
    tile_size: int | tuple[int, int, int],
) -> tuple[int, int, int]:
    if isinstance(tile_size, int):
        dims = (tile_size, tile_size, tile_size)
    else:
        if len(tile_size) != 3:
            raise ValueError(f"tile_size must be int or 3-tuple, got {tile_size}.")
        dims = tuple(tile_size)
    for name, d in zip(("tile_d", "tile_h", "tile_w"), dims):
        _validate_power_of_two(name, d)
        if d < 4:
            raise ValueError(f"{name} must be >= 4 for overlap trimming, got {d}.")
    return dims


def resize_3d_volume(
    frame: ImageFrame,
    size: tuple[int, int, int] | None,
    require_power_of_two: bool = False,
) -> np.ndarray:
    """Validate and optionally resize a 3D DHW ImageFrame to float64."""
    if frame.layout != "DHW":
        raise ValueError(
            f"Expected 3D grayscale layout 'DHW', got {frame.layout!r} for {frame.source_id!r}."
        )
    arr = np.asarray(frame.data, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr.shape}.")

    if size is not None and tuple(arr.shape) != tuple(size):
        factors = tuple(dst / src for dst, src in zip(size, arr.shape))
        arr = zoom(arr, zoom=factors, order=1)

    if require_power_of_two:
        for name, dim in zip(("depth", "height", "width"), arr.shape):
            _validate_power_of_two(name, int(dim))

    return arr


def preprocess_volume_to_qbits(
    volume: np.ndarray,
    config: VolumeEdgeConfig,
) -> np.ndarray:
    """Optionally smooth, percentile-stretch, and quantize a 3D volume to [0, 2^q - 1]."""
    if not (1 <= config.num_intensity_bits <= 8):
        raise ValueError(
            f"num_intensity_bits must be in [1, 8], got {config.num_intensity_bits}."
        )

    work = np.asarray(volume, dtype=float)
    if config.smooth_sigma > 0.0:
        work = gaussian_filter(work, sigma=config.smooth_sigma)

    if config.contrast_stretch:
        p_lo, p_hi = config.stretch_percentiles
        lo, hi = np.percentile(work, [p_lo, p_hi])
        if hi <= lo:
            lo, hi = float(work.min()), float(work.max())
        norm = np.zeros_like(work) if hi <= lo else np.clip((work - lo) / (hi - lo), 0.0, 1.0)
    else:
        max_possible = 255.0 if work.max() <= 255.0 else float(work.max())
        norm = np.zeros_like(work) if max_possible <= 0.0 else np.clip(work / max_possible, 0.0, 1.0)

    levels = 1 << config.num_intensity_bits
    return np.clip(np.floor(norm * levels), 0, levels - 1).astype(int)


def classical_noncyclic_reference_edges_3d(
    volume: np.ndarray,
    threshold: int,
) -> np.ndarray:
    """Vectorized 3D darker-voxel finite-difference reference (no cyclic wrap)."""
    arr = np.asarray(volume, dtype=int)
    edges = np.zeros_like(arr)

    # X axis
    dx = arr[:, :, 1:] - arr[:, :, :-1]
    strong_x = np.abs(dx) > threshold
    edges[:, :, 1:] |= (strong_x & (dx < 0)).astype(int)
    edges[:, :, :-1] |= (strong_x & (dx > 0)).astype(int)

    # Y axis
    dy = arr[:, 1:, :] - arr[:, :-1, :]
    strong_y = np.abs(dy) > threshold
    edges[:, 1:, :] |= (strong_y & (dy < 0)).astype(int)
    edges[:, :-1, :] |= (strong_y & (dy > 0)).astype(int)

    # Z axis
    dz = arr[1:, :, :] - arr[:-1, :, :]
    strong_z = np.abs(dz) > threshold
    edges[1:, :, :] |= (strong_z & (dz < 0)).astype(int)
    edges[:-1, :, :] |= (strong_z & (dz > 0)).astype(int)

    return edges


def classical_sobel_3d_edges(
    volume: np.ndarray,
    threshold: float,
    cyclic: bool = False,
) -> np.ndarray:
    """3D 3x3x3 Sobel edge detector normalized to intensity-step units.

    Divides the 3D Sobel magnitude by 16 so an axis-aligned step of height
    Delta I produces a response of Delta I.
    """
    arr = np.asarray(volume, dtype=float)
    mode = "wrap" if cyclic else "nearest"
    gz = sobel(arr, axis=0, mode=mode)
    gy = sobel(arr, axis=1, mode=mode)
    gx = sobel(arr, axis=2, mode=mode)
    mag = np.sqrt(gx * gx + gy * gy + gz * gz) / 16.0
    return (mag > threshold).astype(int)


def _active_axes_for_tile(patch: np.ndarray, threshold: int) -> list[Axis3D]:
    """Return only axes whose non-cyclic interior differences can exceed threshold."""
    active: list[Axis3D] = []
    for axis_name, axis_idx in (("x", 2), ("y", 1), ("z", 0)):
        if int(np.abs(np.diff(patch, axis=axis_idx)).max()) > threshold:
            active.append(axis_name)
    return active


def run_volume_edge_detection(
    frame: ImageFrame,
    config: VolumeEdgeConfig = VolumeEdgeConfig(),
) -> VolumeEdgeResult:
    """Run 3D quantum edge detection on a complex volumetric ImageFrame."""
    t0 = perf_counter()
    tiled = config.tile_size is not None
    resized = resize_3d_volume(frame, config.size, require_power_of_two=not tiled)
    quantized = preprocess_volume_to_qbits(resized, config)
    sim = AerSimulator()

    if not tiled:
        edges, _ = run_3d_axis_separated_edge_detection(
            quantized,
            threshold=config.threshold,
            num_intensity_bits=config.num_intensity_bits,
            shots=config.shots,
            min_counts=config.min_counts,
            compressed=config.compressed,
            seed=config.seed,
            simulator=sim,
        )
        ref = classical_reference_edges_3d(quantized, threshold=config.threshold)
        return VolumeEdgeResult(
            frame=frame,
            resized_volume=resized,
            quantized_volume=quantized,
            edges=edges,
            reference_edges=ref,
            tiles_total=1,
            tiles_executed=1,
            axis_circuits_run=3,
            elapsed_s=perf_counter() - t0,
        )

    assert config.tile_size is not None
    td, th, tw = _normalize_tile_size(config.tile_size)
    in_d, in_h, in_w = td - 2, th - 2, tw - 2
    depth, height, width = quantized.shape

    nz_tiles = math.ceil(depth / in_d)
    ny_tiles = math.ceil(height / in_h)
    nx_tiles = math.ceil(width / in_w)
    tiles_total = nz_tiles * ny_tiles * nx_tiles

    pad_d = nz_tiles * in_d + 2
    pad_h = ny_tiles * in_h + 2
    pad_w = nx_tiles * in_w + 2
    padded = np.pad(
        quantized,
        ((1, pad_d - depth - 1), (1, pad_h - height - 1), (1, pad_w - width - 1)),
        mode="edge",
    )
    stitched = np.zeros((nz_tiles * in_d, ny_tiles * in_h, nx_tiles * in_w), dtype=int)

    tiles_executed = 0
    axis_circuits_run = 0
    tile_idx = 0

    for tz in range(nz_tiles):
        for ty in range(ny_tiles):
            for tx in range(nx_tiles):
                z0, y0, x0 = tz * in_d, ty * in_h, tx * in_w
                patch = padded[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw]

                if config.skip_flat_tiles:
                    axes_to_run = _active_axes_for_tile(patch, config.threshold)
                else:
                    axes_to_run = ["x", "y", "z"]

                if axes_to_run:
                    tile_seed = None if config.seed is None else config.seed + tile_idx * 10
                    patch_edges, _ = run_3d_axis_separated_edge_detection(
                        patch,
                        threshold=config.threshold,
                        num_intensity_bits=config.num_intensity_bits,
                        shots=config.shots,
                        min_counts=config.min_counts,
                        compressed=config.compressed,
                        seed=tile_seed,
                        axes=axes_to_run,
                        simulator=sim,
                    )
                    stitched[
                        z0 : z0 + in_d, y0 : y0 + in_h, x0 : x0 + in_w
                    ] = patch_edges[1:-1, 1:-1, 1:-1]
                    tiles_executed += 1
                    axis_circuits_run += len(axes_to_run)

                tile_idx += 1
                if config.verbose and (tile_idx % max(1, tiles_total // 6) == 0 or tile_idx == tiles_total):
                    print(
                        f"  [{frame.source_id}] tile {tile_idx}/{tiles_total} "
                        f"(active: {tiles_executed}, circuits: {axis_circuits_run}, "
                        f"elapsed: {perf_counter() - t0:.1f}s)"
                    )

    edges = stitched[:depth, :height, :width]
    ref = classical_noncyclic_reference_edges_3d(quantized, threshold=config.threshold)
    return VolumeEdgeResult(
        frame=frame,
        resized_volume=resized,
        quantized_volume=quantized,
        edges=edges,
        reference_edges=ref,
        tiles_total=tiles_total,
        tiles_executed=tiles_executed,
        axis_circuits_run=axis_circuits_run,
        elapsed_s=perf_counter() - t0,
    )


def process_volume_source(
    source: ImageSource,
    config: VolumeEdgeConfig = VolumeEdgeConfig(),
    max_volumes: int | None = None,
) -> Iterator[VolumeEdgeResult]:
    """Run 3D quantum edge detection lazily across any 3D ImageSource."""
    stream = source.frames() if max_volumes is None else islice(source.frames(), max_volumes)
    for frame in stream:
        yield run_volume_edge_detection(frame, config)