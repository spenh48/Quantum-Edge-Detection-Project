"""Circuit resource, runtime, and accuracy benchmarks for NEQR edge detection.

Compares decomposed quantum circuit costs (qubits, CX count, 2-qubit depth)
and AerSimulator execution time against classical finite-difference and Sobel
baselines.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from qiskit import QuantumCircuit, transpile

from qed_project.arithmetic import build_abs_diff_circuit
from qed_project.neqr import build_neqr_oracle, infer_image_params
from qed_project.pipeline import (
    build_full_edge_detection_circuit,
    classical_reference_edges,
    run_axis_separated_edge_detection,
    run_quantum_edge_detection,
)
from qed_project.shift import (
    build_edge_shift_circuit,
    build_single_axis_edge_circuit,
)
from qed_project.threshold import build_threshold_circuit

BackendMode = Literal["unified", "axis_separated"]


@dataclass(frozen=True)
class CircuitMetrics:
    """Decomposed gate-level metrics for a QuantumCircuit."""

    name: str
    num_qubits: int
    total_gates: int
    single_qubit_gates: int
    cx_count: int
    depth: int
    cx_depth: int
    transpile_time_s: float


@dataclass(frozen=True)
class EdgeAccuracy:
    """Binary edge-map agreement metrics against a reference map."""

    precision: float
    recall: float
    f1: float
    iou: float
    exact_match: bool


@dataclass(frozen=True)
class PipelineBenchmarkRow:
    """Combined quantum and classical benchmark results for one configuration."""

    size: tuple[int, int]
    q: int
    threshold: int
    backend_mode: BackendMode
    metrics: CircuitMetrics
    quantum_build_and_sim_s: float | None
    classical_ref_ms: float
    classical_sobel_ms: float
    vs_reference: EdgeAccuracy | None
    vs_sobel: EdgeAccuracy | None


def make_test_pattern(size: tuple[int, int], num_intensity_bits: int) -> np.ndarray:
    """Generate a reproducible geometric grayscale test image for scaling sweeps."""
    height, width = size
    max_val = (1 << num_intensity_bits) - 1
    mid_val = max_val // 2

    img = np.full((height, width), max_val, dtype=int)
    y0, y1 = height // 4, (3 * height) // 4
    x0, x1 = width // 4, (3 * width) // 4
    img[y0:y1, x0:x1] = 0

    # Inner mid-tone patch to exercise multi-level gradients when q >= 2
    if height >= 8 and width >= 8 and mid_val > 0:
        img[y0 + 1 : y0 + max(2, height // 8), x0 + 1 : x0 + max(2, width // 8)] = mid_val
    return img


def measure_circuit_resources(
    qc: QuantumCircuit,
    name: str | None = None,
    basis_gates: Sequence[str] = ("u", "cx"),
    optimization_level: int = 0,
) -> CircuitMetrics:
    """Transpile a circuit to 1q + 2q basis gates and measure exact gate/depth costs."""
    t0 = perf_counter()
    tqc = transpile(
        qc,
        basis_gates=list(basis_gates),
        optimization_level=optimization_level,
    )
    elapsed = perf_counter() - t0

    ops = dict(tqc.count_ops())
    ops.pop("barrier", None)
    ops.pop("measure", None)

    cx_count = int(ops.get("cx", 0))
    total_gates = int(sum(ops.values()))
    single_qubit_gates = total_gates - cx_count
    cx_depth = int(tqc.depth(lambda instr: instr.operation.num_qubits == 2))

    return CircuitMetrics(
        name=name or qc.name,
        num_qubits=tqc.num_qubits,
        total_gates=total_gates,
        single_qubit_gates=single_qubit_gates,
        cx_count=cx_count,
        depth=int(tqc.depth()),
        cx_depth=cx_depth,
        transpile_time_s=elapsed,
    )


def benchmark_submodules(
    image: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    optimization_level: int = 0,
    compressed: bool = True,
) -> list[CircuitMetrics]:
    """Compare decomposed gate costs of each submodule in the NEQR pipeline."""
    arr = np.asarray(image)
    _, _, q = infer_image_params(arr, num_intensity_bits)

    circuits = [
        ("NEQR oracle (1x)", build_neqr_oracle(arr, q, compressed=compressed)),
        ("AbsDiff (Cuccaro)", build_abs_diff_circuit(q)),
        (
            "Shift (core, no c-NEQR)",
            build_edge_shift_circuit(
                arr, direction="x", num_intensity_bits=q, reencode_intensity=False, compressed=compressed
            ),
        ),
        (
            "Shift (with c-NEQR†/NEQR)",
            build_edge_shift_circuit(
                arr, direction="x", num_intensity_bits=q, reencode_intensity=True, compressed=compressed
            ),
        ),
        (f"Threshold (FTPO+QPA, T={threshold})", build_threshold_circuit(q, threshold)),
        (
            "Full 2D Pipeline (Steps 1–7)",
            build_full_edge_detection_circuit(
                arr, threshold=threshold, num_intensity_bits=q, measure=False, compressed=compressed
            ),
        ),
    ]
    return [
        measure_circuit_resources(
            circ, name=label, optimization_level=optimization_level
        )
        for label, circ in circuits
    ]


def classical_sobel_edges(
    image: np.ndarray,
    threshold: float,
    cyclic: bool = True,
) -> np.ndarray:
    """Pure-NumPy 3x3 Sobel edge detector scaled to match intensity-step units.

    Divides the gradient magnitude by 4 so a clean vertical/horizontal step of
    magnitude Delta I produces a Sobel response of Delta I.
    """
    arr = np.asarray(image, dtype=float)
    pad_mode = "wrap" if cyclic else "edge"
    p = np.pad(arr, 1, mode=pad_mode)

    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    mag = np.hypot(gx, gy) / 4.0
    return (mag > threshold).astype(int)


def compute_edge_accuracy(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
) -> EdgeAccuracy:
    """Compute Precision, Recall, F1, and IoU between two binary edge maps."""
    pred = np.asarray(predicted, dtype=bool)
    truth = np.asarray(ground_truth, dtype=bool)

    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())

    if tp == 0 and fp == 0 and fn == 0:
        return EdgeAccuracy(1.0, 1.0, 1.0, 1.0, True)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return EdgeAccuracy(
        precision=precision,
        recall=recall,
        f1=f1,
        iou=iou,
        exact_match=bool(np.array_equal(pred, truth)),
    )


def _time_classical_ms(fn, repeats: int = 100) -> float:
    t0 = perf_counter()
    for _ in range(repeats):
        fn()
    return ((perf_counter() - t0) / repeats) * 1000.0


def benchmark_pipeline_config(
    image: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    backend_mode: BackendMode = "axis_separated",
    shots: int = 16384,
    run_simulation: bool = True,
    optimization_level: int = 0,
    classical_repeats: int = 100,
    seed: int | None = 42,
    compressed: bool = True,
) -> PipelineBenchmarkRow:
    """Benchmark circuit resources, simulator runtime, and classical baselines."""
    arr = np.asarray(image)
    _, _, q = infer_image_params(arr, num_intensity_bits)

    if backend_mode == "unified":
        raw_qc = build_full_edge_detection_circuit(
            arr, threshold=threshold, num_intensity_bits=q, measure=False, compressed=compressed
        )
        label = f"{arr.shape[0]}x{arr.shape[1]} q={q} (unified)"
    elif backend_mode == "axis_separated":
        # Measure one axis pass (both X and Y share identical resource cost on square images)
        raw_qc = build_single_axis_edge_circuit(
            arr,
            threshold=threshold,
            direction="x",
            num_intensity_bits=q,
            reencode_intensity=False,
            compressed=compressed,
        )
        label = f"{arr.shape[0]}x{arr.shape[1]} q={q} (1-axis pass)"
    else:
        raise ValueError(f"Unknown backend_mode: {backend_mode!r}")

    metrics = measure_circuit_resources(
        raw_qc, name=label, optimization_level=optimization_level
    )

    # Time classical baselines
    ref_edges = classical_reference_edges(arr, threshold=threshold)
    sobel_edges = classical_sobel_edges(arr, threshold=threshold, cyclic=True)
    classical_ref_ms = _time_classical_ms(
        lambda: classical_reference_edges(arr, threshold=threshold),
        repeats=classical_repeats,
    )
    classical_sobel_ms = _time_classical_ms(
        lambda: classical_sobel_edges(arr, threshold=threshold, cyclic=True),
        repeats=classical_repeats,
    )

    sim_time_s: float | None = None
    vs_ref: EdgeAccuracy | None = None
    vs_sobel: EdgeAccuracy | None = None

    if run_simulation:
        t0 = perf_counter()
        if backend_mode == "unified":
            q_edges, _, _ = run_quantum_edge_detection(
                arr,
                threshold=threshold,
                num_intensity_bits=q,
                shots=shots,
                seed=seed,
                compressed=compressed,
            )
        else:
            q_edges, _, _ = run_axis_separated_edge_detection(
                arr,
                threshold=threshold,
                num_intensity_bits=q,
                shots=shots,
                seed=seed,
                compressed=compressed,
            )
        sim_time_s = perf_counter() - t0
        vs_ref = compute_edge_accuracy(q_edges, ref_edges)
        vs_sobel = compute_edge_accuracy(q_edges, sobel_edges)

    return PipelineBenchmarkRow(
        size=(arr.shape[0], arr.shape[1]),
        q=q,
        threshold=threshold,
        backend_mode=backend_mode,
        metrics=metrics,
        quantum_build_and_sim_s=sim_time_s,
        classical_ref_ms=classical_ref_ms,
        classical_sobel_ms=classical_sobel_ms,
        vs_reference=vs_ref,
        vs_sobel=vs_sobel,
    )


def format_metrics_table(metrics_list: Sequence[CircuitMetrics]) -> str:
    """Render a clean text table of CircuitMetrics for notebooks and logs."""
    header = (
        f"{'Module':<30} | {'Qubits':>6} | {'Total':>8} | "
        f"{'CX':>8} | {'Depth':>7} | {'CX Depth':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in metrics_list:
        lines.append(
            f"{m.name:<30} | {m.num_qubits:>6} | {m.total_gates:>8,} | "
            f"{m.cx_count:>8,} | {m.depth:>7,} | {m.cx_depth:>8,}"
        )
    return "\n".join(lines)