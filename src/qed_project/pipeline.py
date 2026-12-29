"""Full 2D quantum edge detection pipeline (Steps 1–7, Fig. 3).

Wires NEQR encoding, X/Y directional gradients, direction-aware edge shifting,
Quantum Partitioning Algorithm thresholding, and reversible OR into a single
quantum circuit, plus AerSimulator shot-based reconstruction.
"""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from qed_project.arithmetic import (
    apply_decrement,
    apply_increment,
    build_abs_diff_circuit,
)
from qed_project.neqr import (
    apply_copy,
    build_neqr_oracle,
    infer_image_params,
)
from qed_project.shift import (
    build_edge_shift_circuit,
    build_single_axis_edge_circuit,
)
from qed_project.threshold import build_threshold_circuit


def build_full_edge_detection_circuit(
    image: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    measure: bool = True,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build the unified Steps 1–7 2D quantum edge detection circuit (Fig. 3).

    Total qubits: nx + ny + 3*q + 8.
    """
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    i1 = QuantumRegister(q, "i1")
    i2 = QuantumRegister(q, "i2")
    grad_x = QuantumRegister(q, "grad_x")
    sign_x = QuantumRegister(1, "sign_x")
    sign_y = QuantumRegister(1, "sign_y")
    carry = QuantumRegister(1, "carry")
    a1 = QuantumRegister(1, "a1")
    a2 = QuantumRegister(1, "a2")
    out_x = QuantumRegister(1, "output_x")
    out_y = QuantumRegister(1, "output_y")
    out = QuantumRegister(1, "output")

    qregs = [x_reg, y_reg, i1, i2, grad_x, sign_x, sign_y, carry, a1, a2, out_x, out_y, out]
    if measure:
        c_x = ClassicalRegister(nx, "cx")
        c_y = ClassicalRegister(ny, "cy")
        c_out = ClassicalRegister(1, "cout")
        qc = QuantumCircuit(*qregs, c_x, c_y, c_out, name="QED_2D")
    else:
        qc = QuantumCircuit(*qregs, name="QED_2D")

    neqr_gate = build_neqr_oracle(arr, q, compressed=compressed).to_gate(label="NEQR")
    neqr_inv_gate = neqr_gate.inverse()
    neqr_inv_gate.label = "NEQR†"
    abs_diff_gate = build_abs_diff_circuit(q).to_gate(label="AbsDiff")
    thresh_gate = build_threshold_circuit(q, threshold).to_gate(
        label=f"Threshold(>{threshold})"
    )

    # Step 1: Position superposition, NEQR encoding, X shift, neighbor encoding & copy
    qc.h(x_reg)
    qc.h(y_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i1])
    apply_increment(qc, x_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i2])
    apply_copy(qc, i2, grad_x)
    qc.barrier()

    # Step 2: X-direction absolute gradient
    qc.append(abs_diff_gate, [*i1, *grad_x, sign_x[0], carry[0]])
    qc.barrier()

    # Step 3: Reset I2 to |0> and restore x position
    qc.append(neqr_inv_gate, [*x_reg, *y_reg, *i2])
    apply_decrement(qc, x_reg)
    qc.barrier()

    # Step 4: Direction-aware edge shifting along X (with I1 re-encoding for Step 6)
    shift_x_gate = build_edge_shift_circuit(
        arr, direction="x", num_intensity_bits=q, reencode_intensity=True, compressed=compressed
    ).to_gate(label="Shift_X")
    qc.append(shift_x_gate, [*x_reg, *y_reg, *i1, sign_x[0], a1[0]])
    qc.barrier()

    # Step 5: Masked quantum thresholding for X edges
    qc.append(thresh_gate, [*grad_x, sign_x[0], a1[0], out_x[0]])
    qc.barrier()

    # Step 6: Y-direction gradient, shift, and thresholding (reusing I2 for GradY)
    apply_increment(qc, y_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i2])
    apply_decrement(qc, y_reg)
    qc.append(abs_diff_gate, [*i1, *i2, sign_y[0], carry[0]])

    shift_y_gate = build_edge_shift_circuit(
        arr, direction="y", num_intensity_bits=q, reencode_intensity=False
    ).to_gate(label="Shift_Y")
    qc.append(shift_y_gate, [*x_reg, *y_reg, *i1, sign_y[0], a2[0]])
    qc.append(thresh_gate, [*i2, sign_y[0], a2[0], out_y[0]])
    qc.barrier()

    # Step 7: Reversible quantum OR -> |output> = |output_x OR output_y>
    qc.cx(out_x[0], out[0])
    qc.cx(out_y[0], out[0])
    qc.ccx(out_x[0], out_y[0], out[0])

    if measure:
        qc.measure(x_reg, c_x)
        qc.measure(y_reg, c_y)
        qc.measure(out, c_out)

    return qc


def _sample_edge_counts(
    qc: QuantumCircuit,
    shape: tuple[int, int],
    shots: int,
    seed: int | None = 42,
) -> np.ndarray:
    """Transpile to AerSimulator native gates (preserving MCX) and tally output==1 hits."""
    sim = AerSimulator()
    tqc = transpile(qc, backend=sim, optimization_level=0)
    counts = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()

    count_map = np.zeros(shape, dtype=int)
    for bitstring, count in counts.items():
        # Classical registers added as (cx, cy, cout) format as "cout cy cx"
        out_bits, y_bits, x_bits = bitstring.split()
        if out_bits == "1":
            x = int(x_bits, 2)
            y = int(y_bits, 2)
            count_map[y, x] += count

    return count_map


def run_quantum_edge_detection(
    image: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    shots: int = 16384,
    min_counts: int = 1,
    seed: int | None = 42,
    compressed: bool = True,
) -> tuple[np.ndarray, np.ndarray, QuantumCircuit]:
    """Run the full unified Steps 1–7 circuit on AerSimulator.

    Returns:
        edge_map:  Binary 2D array (1 = detected edge, 0 = non-edge).
        count_map: Raw shot counts where |output> == |1> for each pixel (y, x).
        qc:        The constructed QuantumCircuit.
    """
    arr = np.asarray(image)
    qc = build_full_edge_detection_circuit(
        arr, threshold=threshold, num_intensity_bits=num_intensity_bits, measure=True, compressed=compressed
    )
    count_map = _sample_edge_counts(qc, arr.shape, shots=shots, seed=seed)
    edge_map = (count_map >= min_counts).astype(int)
    return edge_map, count_map, qc


def run_axis_separated_edge_detection(
    image: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    shots: int = 16384,
    min_counts: int = 1,
    seed: int | None = 42,
    compressed: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run X and Y edge circuits separately and combine via classical OR.

    Saves 4 qubits and skips Step 4 controlled NEQR re-encoding, making 16x16
    simulations fast on a laptop (matching Section IV-B's scaling approach).
    """
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    axis_maps = []
    for offset, direction in enumerate(("x", "y")):
        qc = build_single_axis_edge_circuit(
            arr,
            threshold=threshold,
            direction=direction,
            num_intensity_bits=q,
            reencode_intensity=False,
            compressed=compressed,
        )
        c_x = ClassicalRegister(nx, "cx")
        c_y = ClassicalRegister(ny, "cy")
        c_out = ClassicalRegister(1, "cout")
        qc.add_register(c_x, c_y, c_out)

        # Register order in build_single_axis_edge_circuit: (x, y, ..., output)
        qc.measure(qc.qregs[0], c_x)
        qc.measure(qc.qregs[1], c_y)
        qc.measure(qc.qregs[-1], c_out)

        axis_seed = None if seed is None else seed + offset
        counts = _sample_edge_counts(qc, arr.shape, shots=shots, seed=axis_seed)
        axis_maps.append((counts >= min_counts).astype(int))

    edges_x, edges_y = axis_maps
    combined = np.bitwise_or(edges_x, edges_y)
    return combined, edges_x, edges_y


def classical_reference_edges(image: np.ndarray, threshold: int) -> np.ndarray:
    """Classical darker-pixel finite-difference reference for verification."""
    arr = np.asarray(image, dtype=int)
    height, width = arr.shape
    edges = np.zeros_like(arr)

    for y in range(height):
        for x in range(width):
            # Horizontal neighbor (cyclic)
            nx_pos = (x + 1) % width
            cur, right = int(arr[y, x]), int(arr[y, nx_pos])
            if abs(right - cur) > threshold:
                if cur > right:
                    edges[y, nx_pos] = 1
                else:
                    edges[y, x] = 1

            # Vertical neighbor (cyclic)
            ny_pos = (y + 1) % height
            down = int(arr[ny_pos, x])
            if abs(down - cur) > threshold:
                if cur > down:
                    edges[ny_pos, x] = 1
                else:
                    edges[y, x] = 1

    return edges