"""NEQR image encoding (naive and ESOP-compressed) and directional gradients.

Implements Steps 1 and 3 of the paper plus N-dimensional ESOP Boolean
minimization for NEQR and controlled-NEQR oracles.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from qed_project.arithmetic import (
    apply_decrement,
    apply_increment,
    build_abs_diff_circuit,
)

# A product term (cube) over position qubit indices: frozenset of (var_id, polarity)
Cube = frozenset[tuple[int, int]]


def infer_nd_params(
    data: np.ndarray,
    num_intensity_bits: int | None = None,
) -> tuple[tuple[int, ...], int]:
    """Validate an N-dimensional power-of-2 integer array and return (axis_bits, q).

    axis_bits matches data.shape order (e.g., (ny, nx) in 2D or (nz, ny, nx) in 3D).
    """
    arr = np.asarray(data)
    if arr.ndim < 1:
        raise ValueError(f"Expected an N-D array (ndim >= 1), got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Intensities must be integers, got dtype {arr.dtype}.")

    axis_bits: list[int] = []
    for axis, dim in enumerate(arr.shape):
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(
                f"Axis {axis} length must be a power of 2 (>= 2), got {dim}."
            )
        axis_bits.append(dim.bit_length() - 1)

    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < 0:
        raise ValueError(f"Intensities must be non-negative, got min {min_val}.")

    min_bits = max(1, max_val.bit_length())
    if num_intensity_bits is None:
        q = min_bits
    else:
        if num_intensity_bits < min_bits:
            raise ValueError(
                f"num_intensity_bits={num_intensity_bits} is too small for max value {max_val}."
            )
        q = num_intensity_bits

    return tuple(axis_bits), q


def infer_image_params(
    image: np.ndarray,
    num_intensity_bits: int | None = None,
) -> tuple[int, int, int]:
    """Validate a 2D integer grayscale image and return (nx, ny, q)."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {arr.shape}.")
    (ny, nx), q = infer_nd_params(arr, num_intensity_bits)
    return nx, ny, q


def _slice_axis(arr: np.ndarray, axis: int, val: int) -> np.ndarray:
    idx = [slice(None)] * arr.ndim
    idx[axis] = val
    return arr[tuple(idx)]


def _estimate_subfunc_cost(sub: np.ndarray) -> float:
    """Heuristic ESOP complexity estimate for a binary sub-table."""
    if not np.any(sub):
        return 0.0
    if np.all(sub):
        return 1.0
    active = 0
    for ax in range(sub.ndim):
        if not np.array_equal(_slice_axis(sub, ax, 0), _slice_axis(sub, ax, 1)):
            active += 1
    ones = int(sub.sum())
    density = min(ones, sub.size - ones) / sub.size
    return float(1 << active) + 2.0 * density


def _esop_recurse(table: np.ndarray, var_ids: tuple[int, ...]) -> list[Cube]:
    """Exact recursive Shannon / Positive-Davio / Negative-Davio ESOP synthesis."""
    if not np.any(table):
        return []
    if np.all(table):
        return [frozenset()]

    # Eliminate all don't-care axes immediately
    active_axes: list[int] = []
    keep_slice: list[int | slice] = [slice(None)] * table.ndim
    for ax in range(table.ndim):
        if np.array_equal(_slice_axis(table, ax, 0), _slice_axis(table, ax, 1)):
            keep_slice[ax] = 0
        else:
            active_axes.append(ax)

    if len(active_axes) < table.ndim:
        table = table[tuple(keep_slice)]
        var_ids = tuple(var_ids[ax] for ax in active_axes)

    best_score = float("inf")
    best_choice: tuple[int, str, np.ndarray, np.ndarray, np.ndarray] | None = None

    for ax in range(table.ndim):
        f0 = _slice_axis(table, ax, 0)
        f1 = _slice_axis(table, ax, 1)
        fxor = np.bitwise_xor(f0, f1)

        c0 = _estimate_subfunc_cost(f0)
        c1 = _estimate_subfunc_cost(f1)
        cx = _estimate_subfunc_cost(fxor)

        # Prefer fewer active controls (Davio leaves one branch uncontrolled)
        candidates = (
            ("shannon", c0 + c1 + 0.15 * (int(c0 > 0) + int(c1 > 0))),
            ("pos_davio", c0 + cx + 0.15 * int(cx > 0)),
            ("neg_davio", c1 + cx + 0.15 * int(cx > 0)),
        )
        for mode, score in candidates:
            if score < best_score:
                best_score = score
                best_choice = (ax, mode, f0, f1, fxor)

    assert best_choice is not None
    ax, mode, f0, f1, fxor = best_choice
    var = var_ids[ax]
    rem_vars = var_ids[:ax] + var_ids[ax + 1 :]

    if mode == "shannon":
        left = _esop_recurse(f0, rem_vars)
        right = _esop_recurse(f1, rem_vars)
        return [c | {(var, 0)} for c in left] + [c | {(var, 1)} for c in right]
    if mode == "pos_davio":
        left = _esop_recurse(f0, rem_vars)
        right = _esop_recurse(fxor, rem_vars)
        return left + [c | {(var, 1)} for c in right]

    # neg_davio: f = f1 ^ (~v & (f0 ^ f1))
    left = _esop_recurse(f1, rem_vars)
    right = _esop_recurse(fxor, rem_vars)
    return left + [c | {(var, 0)} for c in right]


def _simplify_esop_cubes(cubes: list[Cube]) -> list[Cube]:
    """Apply exact distance-1 XOR cube cancellation, merging, and absorption."""
    active: set[Cube] = set()
    for cube in cubes:
        if cube in active:
            active.remove(cube)
        else:
            active.add(cube)

    changed = True
    while changed:
        changed = False
        for cube in list(active):
            if cube not in active:
                continue
            merged = False
            for var, pol in cube:
                base = cube - {(var, pol)}
                opp = base | {(var, 1 - pol)}
                # (A & v=0) ^ (A & v=1) = A
                if opp in active:
                    active.remove(cube)
                    active.remove(opp)
                    if base in active:
                        active.remove(base)
                    else:
                        active.add(base)
                    changed = True
                    merged = True
                    break
                # A ^ (A & v=p) = A & v=(1-p)
                if base in active:
                    active.remove(cube)
                    active.remove(base)
                    if opp in active:
                        active.remove(opp)
                    else:
                        active.add(opp)
                    changed = True
                    merged = True
                    break
            if merged:
                break

    return list(active)


def synthesize_esop_bitplane(bit_plane: np.ndarray) -> list[Cube]:
    """Minimize an N-D binary truth table into an exact ESOP list of cubes.

    Flattens in C-order so bit k of the flat index maps directly to variable k
    (matching pos_qubits = [*x_reg, *y_reg] in 2D and [*x_reg, *y_reg, *z_reg] in 3D).
    """
    flat = np.asarray(bit_plane, dtype=np.uint8).reshape(-1)
    if flat.size < 2 or (flat.size & (flat.size - 1)) != 0:
        raise ValueError(f"Truth table size must be a power of 2, got {flat.size}.")
    num_vars = flat.size.bit_length() - 1
    table = flat.reshape((2,) * num_vars)
    # NumPy reshape places MSB on axis 0 and LSB on axis num_vars - 1
    var_ids = tuple(range(num_vars - 1, -1, -1))
    raw_cubes = _esop_recurse(table, var_ids)
    return _simplify_esop_cubes(raw_cubes)


def compress_neqr_cubes(
    data: np.ndarray,
    num_intensity_bits: int | None = None,
) -> dict[Cube, list[int]]:
    """Minimize all q intensity bit-planes and group shared cubes across bits."""
    arr = np.asarray(data)
    _, q = infer_nd_params(arr, num_intensity_bits)

    grouped: dict[Cube, list[int]] = defaultdict(list)
    for bit in range(q):
        bit_plane = ((arr >> bit) & 1).astype(np.uint8)
        for cube in synthesize_esop_bitplane(bit_plane):
            grouped[cube].append(bit)
    return dict(grouped)


def _apply_multi_cx(
    qc: QuantumCircuit,
    controls: Sequence[Qubit],
    target: Qubit,
) -> None:
    n = len(controls)
    if n == 0:
        qc.x(target)
    elif n == 1:
        qc.cx(controls[0], target)
    elif n == 2:
        qc.ccx(controls[0], controls[1], target)
    else:
        qc.mcx(list(controls), target)


def append_neqr_oracle(
    qc: QuantumCircuit,
    pos_qubits: Sequence[Qubit],
    intensity: Sequence[Qubit],
    data: np.ndarray,
    extra_controls: Sequence[Qubit] = (),
    compressed: bool = True,
) -> None:
    """Append an N-D NEQR (or controlled-NEQR) oracle onto qc.

    pos_qubits must be ordered from innermost (fastest-varying) axis to outermost:
        2D (H, W):    [*x_reg, *y_reg]
        3D (D, H, W): [*x_reg, *y_reg, *z_reg]
    """
    arr = np.asarray(data)
    axis_bits, q = infer_nd_params(arr, num_intensity_bits=len(intensity))
    num_pos = sum(axis_bits)
    if len(pos_qubits) != num_pos:
        raise ValueError(
            f"Expected {num_pos} position qubits for shape {arr.shape}, got {len(pos_qubits)}."
        )

    if compressed:
        grouped = compress_neqr_cubes(arr, num_intensity_bits=q)
        # Sort by zero-polarity control mask so incremental X toggles stay minimal
        ordered = sorted(
            grouped.items(),
            key=lambda kv: (
                tuple(sorted(var for var, pol in kv[0] if pol == 0)),
                len(kv[0]),
            ),
        )
        flipped: set[int] = set()
        for cube, target_bits in ordered:
            zero_vars = {var for var, pol in cube if pol == 0}
            for var in sorted(flipped ^ zero_vars):
                qc.x(pos_qubits[var])
            flipped = zero_vars

            ctrl_qubits = [*extra_controls] + [
                pos_qubits[var] for var, _ in sorted(cube)
            ]
            for bit in target_bits:
                _apply_multi_cx(qc, ctrl_qubits, intensity[bit])

        for var in sorted(flipped):
            qc.x(pos_qubits[var])
        return

    # Naive pixel-by-pixel fallback (kept for side-by-side benchmarking)
    flat = arr.reshape(-1)
    controls = [*extra_controls, *pos_qubits]
    for idx, raw_val in enumerate(flat):
        val = int(raw_val)
        if val == 0:
            continue
        zero_qubits = [pos_qubits[k] for k in range(num_pos) if not ((idx >> k) & 1)]
        for qubit in zero_qubits:
            qc.x(qubit)
        for bit in range(q):
            if (val >> bit) & 1:
                _apply_multi_cx(qc, controls, intensity[bit])
        for qubit in zero_qubits:
            qc.x(qubit)


def build_neqr_oracle(
    image: np.ndarray,
    num_intensity_bits: int | None = None,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build the 2D NEQR oracle U_NEQR: |x>|y>|c> -> |x>|y>|c ^ I(x, y)>."""
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    intensity = QuantumRegister(q, "I")
    label = "NEQR" if compressed else "NEQR_naive"
    qc = QuantumCircuit(x_reg, y_reg, intensity, name=label)

    append_neqr_oracle(
        qc,
        pos_qubits=[*x_reg, *y_reg],
        intensity=intensity,
        data=arr,
        compressed=compressed,
    )
    return qc


def apply_copy(
    qc: QuantumCircuit,
    source: Sequence[Qubit],
    target: Sequence[Qubit],
) -> None:
    """Copy a computational basis register into a clean |0> target register."""
    if len(source) != len(target):
        raise ValueError(
            f"Source ({len(source)}) and target ({len(target)}) must have equal length."
        )
    for src_q, dst_q in zip(source, target):
        qc.cx(src_q, dst_q)


def build_directional_gradient_circuit(
    image: np.ndarray,
    direction: str = "x",
    num_intensity_bits: int | None = None,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build Steps 1–3 of the paper for one axis ('x' or 'y')."""
    if direction not in ("x", "y"):
        raise ValueError(f"direction must be 'x' or 'y', got {direction!r}.")

    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    i1 = QuantumRegister(q, "i1")
    i2 = QuantumRegister(q, "i2")
    grad = QuantumRegister(q, "grad")
    sign = QuantumRegister(1, "sign")
    carry = QuantumRegister(1, "carry")

    qc = QuantumCircuit(
        x_reg, y_reg, i1, i2, grad, sign, carry, name=f"Grad_{direction.upper()}"
    )

    neqr_gate = build_neqr_oracle(arr, q, compressed=compressed).to_gate(label="NEQR")
    neqr_inv_gate = neqr_gate.inverse()
    neqr_inv_gate.label = "NEQR†"
    abs_diff_gate = build_abs_diff_circuit(q).to_gate(label="AbsDiff")

    shift_reg = x_reg if direction == "x" else y_reg

    qc.h(x_reg)
    qc.h(y_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i1])

    apply_increment(qc, shift_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i2])
    apply_copy(qc, i2, grad)

    qc.append(abs_diff_gate, [*i1, *grad, sign[0], carry[0]])

    qc.append(neqr_inv_gate, [*x_reg, *y_reg, *i2])
    apply_decrement(qc, shift_reg)

    return qc