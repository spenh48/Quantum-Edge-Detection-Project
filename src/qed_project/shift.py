"""Direction-aware edge shifting (Step 4, Fig. 6).

Conditionally duplicates pixels with bright-to-dark transitions (sign == 1),
shifts the copy onto the darker neighbor pixel, and optionally re-encodes I1
via controlled NEQR† / NEQR so subsequent gradient axes stay consistent.
"""

from collections.abc import Sequence

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from qed_project.neqr import (
    build_directional_gradient_circuit,
    infer_image_params,
)
from qed_project.threshold import build_threshold_circuit


def apply_controlled_increment(
    qc: QuantumCircuit,
    control: Qubit,
    reg: Sequence[Qubit],
) -> None:
    """Controlled modular increment: if control == |1>, maps |pos> -> |pos + 1 mod 2^n>."""
    n = len(reg)
    for i in range(n - 1, 0, -1):
        qc.mcx([control, *reg[:i]], reg[i])
    if n >= 1:
        qc.cx(control, reg[0])


def build_controlled_neqr_oracle(
    image: np.ndarray,
    num_intensity_bits: int | None = None,
) -> QuantumCircuit:
    """Build a controlled NEQR oracle over (control, x, y, I).

    Maps |c>|x>|y>|v> -> |c>|x>|y>|v ^ (c * I(x, y))>. Because the position X
    gates uncompute themselves regardless of control, only the MCX gates need
    the control qubit, and the resulting oracle is self-inverse.
    """
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)
    height, width = arr.shape

    ctrl = QuantumRegister(1, "ctrl")
    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    intensity = QuantumRegister(q, "I")
    qc = QuantumCircuit(ctrl, x_reg, y_reg, intensity, name="c-NEQR")

    controls = [ctrl[0], *x_reg, *y_reg]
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


def build_edge_shift_circuit(
    image: np.ndarray,
    direction: str = "x",
    num_intensity_bits: int | None = None,
    reencode_intensity: bool = True,
) -> QuantumCircuit:
    """Build the Step 4 Direction-Aware Edge Shifting block (Fig. 6).

    Registers:
        x    (nx qubits): X position register.
        y    (ny qubits): Y position register.
        i1   (q qubits):  Primary pixel intensity register I(x, y).
        sign (1 qubit):   Gradient sign qubit (1 = bright-to-dark transition).
        a    (1 qubit):   Clean ancilla initialized to |0>.
    """
    if direction not in ("x", "y"):
        raise ValueError(f"direction must be 'x' or 'y', got {direction!r}.")

    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    i1 = QuantumRegister(q, "i1")
    sign = QuantumRegister(1, "sign")
    a = QuantumRegister(1, "a")

    qc = QuantumCircuit(x_reg, y_reg, i1, sign, a, name=f"Shift_{direction.upper()}")

    # Duplicate sign == 1 states into |sign=0, a=1> (stay) and |sign=1, a=1> (shift)
    qc.cx(sign[0], a[0])
    qc.ch(a[0], sign[0])

    shift_reg = x_reg if direction == "x" else y_reg

    if reencode_intensity:
        c_neqr_gate = build_controlled_neqr_oracle(arr, q).to_gate(label="c-NEQR")
        c_neqr_inv_gate = c_neqr_gate.inverse()
        c_neqr_inv_gate.label = "c-NEQR†"

        # Uncompute I(x, y) on the shifted branch, shift coordinate, re-encode I(x', y')
        qc.append(c_neqr_inv_gate, [sign[0], *x_reg, *y_reg, *i1])
        apply_controlled_increment(qc, sign[0], shift_reg)
        qc.append(c_neqr_gate, [sign[0], *x_reg, *y_reg, *i1])
    else:
        apply_controlled_increment(qc, sign[0], shift_reg)

    return qc


def build_single_axis_edge_circuit(
    image: np.ndarray,
    threshold: int,
    direction: str = "x",
    num_intensity_bits: int | None = None,
    reencode_intensity: bool = True,
) -> QuantumCircuit:
    """Wire Steps 1–5 together for a single gradient direction ('x' or 'y')."""
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    i1 = QuantumRegister(q, "i1")
    i2 = QuantumRegister(q, "i2")
    grad = QuantumRegister(q, "grad")
    sign = QuantumRegister(1, "sign")
    carry = QuantumRegister(1, "carry")
    a = QuantumRegister(1, "a")
    output = QuantumRegister(1, "output")

    qc = QuantumCircuit(
        x_reg, y_reg, i1, i2, grad, sign, carry, a, output,
        name=f"Edge_{direction.upper()}",
    )

    # Steps 1–3: NEQR encoding, neighbor subtraction, and I2 uncomputation
    grad_circ = build_directional_gradient_circuit(
        arr, direction=direction, num_intensity_bits=q
    )
    qc.compose(
        grad_circ,
        qubits=[*x_reg, *y_reg, *i1, *i2, *grad, sign[0], carry[0]],
        inplace=True,
    )

    # Step 4: Direction-aware edge shifting
    shift_gate = build_edge_shift_circuit(
        arr,
        direction=direction,
        num_intensity_bits=q,
        reencode_intensity=reencode_intensity,
    ).to_gate(label=f"Shift_{direction.upper()}")
    qc.append(shift_gate, [*x_reg, *y_reg, *i1, sign[0], a[0]])

    # Step 5: Masked quantum thresholding (QPA)
    thresh_gate = build_threshold_circuit(q, threshold).to_gate(
        label=f"Threshold(>{threshold})"
    )
    qc.append(thresh_gate, [*grad, sign[0], a[0], output[0]])

    return qc