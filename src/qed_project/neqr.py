"""NEQR image encoding and directional gradient preparation.

Implements Steps 1 and 3 of the paper: encoding a 2^ny x 2^nx grayscale image
in the computational basis, generating shifted neighbor pairs, copying into a
gradient register, and uncomputing the temporary neighbor intensity register.
"""

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from qed_project.arithmetic import (
    apply_decrement,
    apply_increment,
    build_abs_diff_circuit,
)


def infer_image_params(
    image: np.ndarray,
    num_intensity_bits: int | None = None,
) -> tuple[int, int, int]:
    """Validate a 2D integer grayscale image and return (nx, ny, q)."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Pixel intensities must be integers, got dtype {arr.dtype}.")

    height, width = arr.shape
    if height < 2 or (height & (height - 1)) != 0:
        raise ValueError(f"Image height must be a power of 2 (>= 2), got {height}.")
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError(f"Image width must be a power of 2 (>= 2), got {width}.")

    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < 0:
        raise ValueError(f"Pixel intensities must be non-negative, got min {min_val}.")

    min_bits = max(1, max_val.bit_length())
    if num_intensity_bits is None:
        q = min_bits
    else:
        if num_intensity_bits < min_bits:
            raise ValueError(
                f"num_intensity_bits={num_intensity_bits} is too small for max value {max_val}."
            )
        q = num_intensity_bits

    nx = width.bit_length() - 1
    ny = height.bit_length() - 1
    return nx, ny, q


def build_neqr_oracle(
    image: np.ndarray,
    num_intensity_bits: int | None = None,
) -> QuantumCircuit:
    """Build the NEQR oracle U_NEQR: |x>|y>|c> -> |x>|y>|c ^ I(x, y)>.

    Pixel (x, y) indexes image[y, x] (row y, column x). Because this circuit
    uses only X and MCX gates controlled on position qubits, it is self-inverse.
    """
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)
    height, width = arr.shape

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    intensity = QuantumRegister(q, "I")
    qc = QuantumCircuit(x_reg, y_reg, intensity, name="NEQR")

    controls = [*x_reg, *y_reg]
    for y in range(height):
        for x in range(width):
            val = int(arr[y, x])
            if val == 0:
                continue

            zero_qubits = [
                x_reg[i] for i in range(nx) if not ((x >> i) & 1)
            ] + [
                y_reg[j] for j in range(ny) if not ((y >> j) & 1)
            ]

            for qubit in zero_qubits:
                qc.x(qubit)

            for bit in range(q):
                if (val >> bit) & 1:
                    qc.mcx(controls, intensity[bit])

            for qubit in zero_qubits:
                qc.x(qubit)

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
) -> QuantumCircuit:
    """Build Steps 1–3 of the paper for one axis ('x' or 'y').

    Maps |0> -> (1/sqrt(H*W)) sum_{x,y} |x>|y>|I(x,y)>|0>||Delta I|>|sign>|0>
    where Delta I = I(x+1, y) - I(x, y) for 'x' or I(x, y+1) - I(x, y) for 'y'
    (with cyclic wrap-around).
    """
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

    neqr_gate = build_neqr_oracle(arr, q).to_gate(label="NEQR")
    neqr_inv_gate = neqr_gate.inverse()
    neqr_inv_gate.label = "NEQR†"
    abs_diff_gate = build_abs_diff_circuit(q).to_gate(label="AbsDiff")

    shift_reg = x_reg if direction == "x" else y_reg

    # Step 1: Position superposition -> encode I1 -> shift -> encode I2 -> copy to grad
    qc.h(x_reg)
    qc.h(y_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i1])

    apply_increment(qc, shift_reg)
    qc.append(neqr_gate, [*x_reg, *y_reg, *i2])
    apply_copy(qc, i2, grad)

    # Step 2: Compute |I2 - I1| in grad and sign bit in sign
    qc.append(abs_diff_gate, [*i1, *grad, sign[0], carry[0]])

    # Step 3: Reset I2 to |0> while shifted, then shift position back down
    qc.append(neqr_inv_gate, [*x_reg, *y_reg, *i2])
    apply_decrement(qc, shift_reg)

    return qc