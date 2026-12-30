"""3D voxel quantum edge detection pipeline (X, Y, and Z axes).

Extends the NEQR gradient-based edge detector to 3D volumes (D x H x W) using
the N-dimensional ESOP compressor in neqr.py, 2q clean-uncomputation register
reuse, and threshold-gated direction-aware shifting (zero multi-axis bleed).
"""

from typing import Literal, Sequence

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from qed_project.arithmetic import (
    apply_decrement,
    apply_increment,
    build_abs_diff_circuit,
)
from qed_project.neqr import append_neqr_oracle, infer_nd_params
from qed_project.shift import apply_controlled_increment
from qed_project.threshold import build_qpa_circuit, build_threshold_circuit

Axis3D = Literal["x", "y", "z"]


def infer_volume_params(
    volume: np.ndarray,
    num_intensity_bits: int | None = None,
) -> tuple[int, int, int, int]:
    """Validate a 3D integer volume (D, H, W) and return (nx, ny, nz, q)."""
    arr = np.asarray(volume)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D volume (D, H, W), got shape {arr.shape}.")
    (nz, ny, nx), q = infer_nd_params(arr, num_intensity_bits)
    return nx, ny, nz, q


def build_neqr_oracle_3d(
    volume: np.ndarray,
    num_intensity_bits: int | None = None,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build the 3D NEQR oracle: |x>|y>|z>|c> -> |x>|y>|z>|c ^ V(z, y, x)>."""
    arr = np.asarray(volume)
    nx, ny, nz, q = infer_volume_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    z_reg = QuantumRegister(nz, "z")
    intensity = QuantumRegister(q, "I")
    label = "NEQR_3D" if compressed else "NEQR_3D_naive"
    qc = QuantumCircuit(x_reg, y_reg, z_reg, intensity, name=label)

    append_neqr_oracle(
        qc,
        pos_qubits=[*x_reg, *y_reg, *z_reg],
        intensity=intensity,
        data=arr,
        compressed=compressed,
    )
    return qc


def build_controlled_neqr_oracle_3d(
    volume: np.ndarray,
    num_intensity_bits: int | None = None,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build a controlled 3D NEQR oracle over (ctrl, x, y, z, I)."""
    arr = np.asarray(volume)
    nx, ny, nz, q = infer_volume_params(arr, num_intensity_bits)

    ctrl = QuantumRegister(1, "ctrl")
    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    z_reg = QuantumRegister(nz, "z")
    intensity = QuantumRegister(q, "I")
    qc = QuantumCircuit(ctrl, x_reg, y_reg, z_reg, intensity, name="c-NEQR_3D")

    append_neqr_oracle(
        qc,
        pos_qubits=[*x_reg, *y_reg, *z_reg],
        intensity=intensity,
        data=arr,
        extra_controls=[ctrl[0]],
        compressed=compressed,
    )
    return qc


def build_single_axis_3d_circuit(
    volume: np.ndarray,
    threshold: int,
    direction: Axis3D = "x",
    num_intensity_bits: int | None = None,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build a lean single-axis 3D edge detection circuit ('x', 'y', or 'z').

    Reuses the clean-uncomputed AbsDiff carry qubit as the Step 4 shift ancilla.
    Total qubits: nx + ny + nz + 2*q + 3 (20 qubits for 8x8x8 q=4; 25 for 4x4x4 q=8).
    """
    if direction not in ("x", "y", "z"):
        raise ValueError(f"direction must be 'x', 'y', or 'z', got {direction!r}.")

    arr = np.asarray(volume)
    nx, ny, nz, q = infer_volume_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    z_reg = QuantumRegister(nz, "z")
    i1 = QuantumRegister(q, "i1")
    i2 = QuantumRegister(q, "i2")
    sign = QuantumRegister(1, "sign")
    anc = QuantumRegister(1, "anc")
    output = QuantumRegister(1, "output")

    qc = QuantumCircuit(
        x_reg, y_reg, z_reg, i1, i2, sign, anc, output,
        name=f"Edge3D_{direction.upper()}",
    )

    pos_qubits = [*x_reg, *y_reg, *z_reg]
    shift_reg = {"x": x_reg, "y": y_reg, "z": z_reg}[direction]

    # Build NEQR once and compose directly (keeps native MCX for fast Aer execution)
    neqr_circ = build_neqr_oracle_3d(arr, q, compressed=compressed)
    abs_diff_circ = build_abs_diff_circuit(q)
    thresh_circ = build_threshold_circuit(q, threshold)

    qc.h(x_reg)
    qc.h(y_reg)
    qc.h(z_reg)
    qc.compose(neqr_circ, qubits=[*pos_qubits, *i1], inplace=True)

    apply_increment(qc, shift_reg)
    qc.compose(neqr_circ, qubits=[*pos_qubits, *i2], inplace=True)
    apply_decrement(qc, shift_reg)

    # In-place absolute gradient in i2; anc serves as carry and uncomputes to |0>
    qc.compose(abs_diff_circ, qubits=[*i1, *i2, sign[0], anc[0]], inplace=True)

    # Reuse clean anc as Step 4 direction-aware shift ancilla (a)
    qc.cx(sign[0], anc[0])
    qc.ch(anc[0], sign[0])
    apply_controlled_increment(qc, sign[0], shift_reg)

    # Masked QPA thresholding
    qc.compose(thresh_circ, qubits=[*i2, sign[0], anc[0], output[0]], inplace=True)
    return qc


def build_full_3d_edge_detection_circuit(
    volume: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    compressed: bool = True,
    measure: bool = True,
) -> QuantumCircuit:
    """Build the unified all-axes 3D quantum edge detection circuit.

    Uses 2q clean-uncomputation register reuse and threshold-gated shifting so
    all three axes execute coherently without multi-axis edge bleed.
    Total qubits: nx + ny + nz + 2*q + 11 (21 qubits for a 4x4x4, q=2 volume).
    """
    arr = np.asarray(volume)
    nx, ny, nz, q = infer_volume_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    z_reg = QuantumRegister(nz, "z")
    i1 = QuantumRegister(q, "i1")
    i2 = QuantumRegister(q, "i2")
    carry = QuantumRegister(1, "carry")
    sign_x = QuantumRegister(1, "sign_x")
    sign_y = QuantumRegister(1, "sign_y")
    sign_z = QuantumRegister(1, "sign_z")
    a_x = QuantumRegister(1, "a_x")
    a_y = QuantumRegister(1, "a_y")
    a_z = QuantumRegister(1, "a_z")
    out_x = QuantumRegister(1, "out_x")
    out_y = QuantumRegister(1, "out_y")
    out_z = QuantumRegister(1, "out_z")
    out = QuantumRegister(1, "output")

    qregs = [
        x_reg, y_reg, z_reg, i1, i2, carry,
        sign_x, sign_y, sign_z, a_x, a_y, a_z,
        out_x, out_y, out_z, out,
    ]
    if measure:
        c_x = ClassicalRegister(nx, "cx")
        c_y = ClassicalRegister(ny, "cy")
        c_z = ClassicalRegister(nz, "cz")
        c_out = ClassicalRegister(1, "cout")
        qc = QuantumCircuit(*qregs, c_x, c_y, c_z, c_out, name="QED_3D")
    else:
        qc = QuantumCircuit(*qregs, name="QED_3D")

    pos_qubits = [*x_reg, *y_reg, *z_reg]
    neqr_gate = build_neqr_oracle_3d(arr, q, compressed=compressed).to_gate(
        label="NEQR_3D"
    )
    neqr_inv_gate = neqr_gate.inverse()
    neqr_inv_gate.label = "NEQR_3D†"

    c_neqr_gate = build_controlled_neqr_oracle_3d(
        arr, q, compressed=compressed
    ).to_gate(label="c-NEQR_3D")
    c_neqr_inv_gate = c_neqr_gate.inverse()
    c_neqr_inv_gate.label = "c-NEQR_3D†"

    abs_diff_gate = build_abs_diff_circuit(q).to_gate(label="AbsDiff")
    abs_diff_inv_gate = abs_diff_gate.inverse()
    abs_diff_inv_gate.label = "AbsDiff†"

    qpa_gate = build_qpa_circuit(q, threshold).to_gate(label=f"QPA(>{threshold})")

    # Initial 3D voxel superposition and NEQR encoding into i1
    qc.h(x_reg)
    qc.h(y_reg)
    qc.h(z_reg)
    qc.append(neqr_gate, [*pos_qubits, *i1])
    qc.barrier()

    axes_plan = [
        (x_reg, sign_x[0], a_x[0], out_x[0], True),
        (y_reg, sign_y[0], a_y[0], out_y[0], True),
        (z_reg, sign_z[0], a_z[0], out_z[0], False),
    ]

    for shift_reg, sign_q, a_q, out_q, reencode in axes_plan:
        # 1. Load neighbor intensity into i2 and compute |Delta I| + sign
        apply_increment(qc, shift_reg)
        qc.append(neqr_gate, [*pos_qubits, *i2])
        apply_decrement(qc, shift_reg)
        qc.append(abs_diff_gate, [*i1, *i2, sign_q, carry[0]])

        # 2. Threshold |Delta I| > T and flag bright-to-dark true edges in a_q
        qc.append(qpa_gate, [*i2, out_q])
        qc.ccx(sign_q, out_q, a_q)

        # 3. Cleanly uncompute i2 and sign_q back to |0> before shifting
        qc.append(abs_diff_inv_gate, [*i1, *i2, sign_q, carry[0]])
        apply_increment(qc, shift_reg)
        qc.append(neqr_inv_gate, [*pos_qubits, *i2])
        apply_decrement(qc, shift_reg)

        # 4. Threshold-gated direction-aware shift (zero sub-threshold bleed)
        qc.ch(a_q, sign_q)
        qc.x(sign_q)
        qc.ccx(a_q, sign_q, out_q)  # Clear out_q on unshifted duplicate (a=1, sign=0)
        qc.x(sign_q)

        if reencode:
            qc.append(c_neqr_inv_gate, [sign_q, *pos_qubits, *i1])
            apply_controlled_increment(qc, sign_q, shift_reg)
            qc.append(c_neqr_gate, [sign_q, *pos_qubits, *i1])
        else:
            apply_controlled_increment(qc, sign_q, shift_reg)
        qc.barrier()

    # Exact 3-way reversible OR: output = out_x OR out_y OR out_z
    qc.x([out_x[0], out_y[0], out_z[0], out[0]])
    qc.mcx([out_x[0], out_y[0], out_z[0]], out[0])
    qc.x([out_x[0], out_y[0], out_z[0]])

    if measure:
        qc.measure(x_reg, c_x)
        qc.measure(y_reg, c_y)
        qc.measure(z_reg, c_z)
        qc.measure(out, c_out)

    return qc


def _sample_3d_edge_counts(
    qc: QuantumCircuit,
    shape: tuple[int, int, int],
    shots: int,
    seed: int | None = 42,
    simulator: AerSimulator | None = None,
) -> np.ndarray:
    sim = simulator if simulator is not None else AerSimulator()
    tqc = transpile(qc, backend=sim, optimization_level=0)
    counts = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()

    count_map = np.zeros(shape, dtype=int)
    for bitstring, count in counts.items():
        # Classical registers added as (cx, cy, cz, cout) format as "cout cz cy cx"
        out_bits, z_bits, y_bits, x_bits = bitstring.split()
        if out_bits == "1":
            x = int(x_bits, 2)
            y = int(y_bits, 2)
            z = int(z_bits, 2)
            count_map[z, y, x] += count

    return count_map


def run_3d_quantum_edge_detection(
    volume: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    shots: int = 32768,
    min_counts: int = 1,
    compressed: bool = True,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, QuantumCircuit]:
    """Run the unified 3D X+Y+Z circuit on AerSimulator."""
    arr = np.asarray(volume)
    qc = build_full_3d_edge_detection_circuit(
        arr,
        threshold=threshold,
        num_intensity_bits=num_intensity_bits,
        compressed=compressed,
        measure=True,
    )
    count_map = _sample_3d_edge_counts(qc, arr.shape, shots=shots, seed=seed)
    edge_map = (count_map >= min_counts).astype(int)
    return edge_map, count_map, qc


def run_3d_axis_separated_edge_detection(
    volume: np.ndarray,
    threshold: int,
    num_intensity_bits: int | None = None,
    shots: int = 32768,
    min_counts: int = 1,
    compressed: bool = True,
    seed: int | None = 42,
    axes: Sequence[Axis3D] = ("x", "y", "z"),
    simulator: AerSimulator | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run selected 3D axes separately and combine via classical OR.

    Uses nx + ny + nz + 2*q + 3 qubits (20 qubits for 8x8x8, q=4).
    """
    arr = np.asarray(volume)
    nx, ny, nz, q = infer_volume_params(arr, num_intensity_bits)
    sim = simulator if simulator is not None else AerSimulator()

    axis_maps: dict[str, np.ndarray] = {}
    combined = np.zeros(arr.shape, dtype=int)

    for offset, direction in enumerate(axes):
        qc = build_single_axis_3d_circuit(
            arr,
            threshold=threshold,
            direction=direction,
            num_intensity_bits=q,
            compressed=compressed,
        )
        c_x = ClassicalRegister(nx, "cx")
        c_y = ClassicalRegister(ny, "cy")
        c_z = ClassicalRegister(nz, "cz")
        c_out = ClassicalRegister(1, "cout")
        qc.add_register(c_x, c_y, c_z, c_out)

        qc.measure(qc.qregs[0], c_x)
        qc.measure(qc.qregs[1], c_y)
        qc.measure(qc.qregs[2], c_z)
        qc.measure(qc.qregs[-1], c_out)

        axis_seed = None if seed is None else seed + offset
        counts = _sample_3d_edge_counts(
            qc, arr.shape, shots=shots, seed=axis_seed, simulator=sim
        )
        edges = (counts >= min_counts).astype(int)
        axis_maps[direction] = edges
        combined = np.bitwise_or(combined, edges)

    return combined, axis_maps


def classical_reference_edges_3d(volume: np.ndarray, threshold: int) -> np.ndarray:
    """Classical 3D darker-voxel finite-difference reference (cyclic wrap)."""
    arr = np.asarray(volume, dtype=int)
    depth, height, width = arr.shape
    edges = np.zeros_like(arr)

    for z in range(depth):
        for y in range(height):
            for x in range(width):
                cur = int(arr[z, y, x])

                nx_pos = (x + 1) % width
                vx = int(arr[z, y, nx_pos])
                if abs(vx - cur) > threshold:
                    edges[z, y, nx_pos if cur > vx else x] = 1

                ny_pos = (y + 1) % height
                vy = int(arr[z, ny_pos, x])
                if abs(vy - cur) > threshold:
                    edges[z, ny_pos if cur > vy else y, x] = 1

                nz_pos = (z + 1) % depth
                vz = int(arr[nz_pos, y, x])
                if abs(vz - cur) > threshold:
                    edges[nz_pos if cur > vz else z, y, x] = 1

    return edges


def make_3d_test_volume(
    shape: tuple[int, int, int] = (8, 8, 8),
    num_intensity_bits: int = 2,
    pattern: Literal["cube", "sphere", "multi_object"] = "sphere",
) -> np.ndarray:
    """Generate synthetic 3D grayscale volumes (dark objects in bright space)."""
    depth, height, width = shape
    max_val = (1 << num_intensity_bits) - 1
    vol = np.full(shape, max_val, dtype=int)

    if pattern == "cube":
        z0, z1 = depth // 4, (3 * depth) // 4
        y0, y1 = height // 4, (3 * height) // 4
        x0, x1 = width // 4, (3 * width) // 4
        vol[z0:z1, y0:y1, x0:x1] = 0
        return vol

    zz, yy, xx = np.ogrid[:depth, :height, :width]
    if pattern == "sphere":
        cz, cy, cx = (depth - 1) / 2.0, (height - 1) / 2.0, (width - 1) / 2.0
        radius = min(depth, height, width) * 0.34
        dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
        vol[dist <= radius] = 0
        return vol

    if pattern == "multi_object":
        # Two distinct 3D obstacles at different depths and intensity levels
        vol[1:4, 1:4, 1:4] = 0
        vol[4:7, 4:7, 4:7] = max(0, max_val - 2)
        return vol

    raise ValueError(f"Unknown 3D pattern: {pattern!r}")