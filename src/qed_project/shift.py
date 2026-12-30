"""Direction-aware edge shifting (Step 4, Fig. 6).

Conditionally duplicates pixels with bright-to-dark transitions (sign == 1),
shifts the copy onto the darker neighbor pixel, and optionally re-encodes I1
via controlled NEQR† / NEQR so subsequent gradient axes stay consistent.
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
from qed_project.neqr import (
    append_neqr_oracle,
    build_directional_gradient_circuit,
    build_neqr_oracle,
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
    compressed: bool = True,
) -> QuantumCircuit:
    """Build a controlled 2D NEQR oracle over (control, x, y, I)."""
    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    ctrl = QuantumRegister(1, "ctrl")
    x_reg = QuantumRegister(nx, "x")
    y_reg = QuantumRegister(ny, "y")
    intensity = QuantumRegister(q, "I")
    qc = QuantumCircuit(ctrl, x_reg, y_reg, intensity, name="c-NEQR")

    append_neqr_oracle(
        qc,
        pos_qubits=[*x_reg, *y_reg],
        intensity=intensity,
        data=arr,
        extra_controls=[ctrl[0]],
        compressed=compressed,
    )
    return qc


def build_edge_shift_circuit(
    image: np.ndarray,
    direction: str = "x",
    num_intensity_bits: int | None = None,
    reencode_intensity: bool = True,
    compressed: bool = True,
) -> QuantumCircuit:
    """Build the Step 4 Direction-Aware Edge Shifting block (Fig. 6)."""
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

    qc.cx(sign[0], a[0])
    qc.ch(a[0], sign[0])

    shift_reg = x_reg if direction == "x" else y_reg

    if reencode_intensity:
        c_neqr_gate = build_controlled_neqr_oracle(
            arr, q, compressed=compressed
        ).to_gate(label="c-NEQR")
        c_neqr_inv_gate = c_neqr_gate.inverse()
        c_neqr_inv_gate.label = "c-NEQR†"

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
    compressed: bool = True,
) -> QuantumCircuit:
    """Wire Steps 1–5 together for a single gradient direction ('x' or 'y').

    When reencode_intensity=False, uses the lean 2*q + 3 layout (eliminating
    the separate grad register and reusing the clean AbsDiff carry qubit).
    """
    if direction not in ("x", "y"):
        raise ValueError(f"direction must be 'x' or 'y', got {direction!r}.")

    arr = np.asarray(image)
    nx, ny, q = infer_image_params(arr, num_intensity_bits)

    if not reencode_intensity:
        x_reg = QuantumRegister(nx, "x")
        y_reg = QuantumRegister(ny, "y")
        i1 = QuantumRegister(q, "i1")
        i2 = QuantumRegister(q, "i2")
        sign = QuantumRegister(1, "sign")
        anc = QuantumRegister(1, "anc")
        output = QuantumRegister(1, "output")

        qc = QuantumCircuit(
            x_reg, y_reg, i1, i2, sign, anc, output,
            name=f"Edge_{direction.upper()}",
        )
        shift_reg = x_reg if direction == "x" else y_reg
        neqr_circ = build_neqr_oracle(arr, q, compressed=compressed)

        qc.h(x_reg)
        qc.h(y_reg)
        qc.compose(neqr_circ, qubits=[*x_reg, *y_reg, *i1], inplace=True)

        apply_increment(qc, shift_reg)
        qc.compose(neqr_circ, qubits=[*x_reg, *y_reg, *i2], inplace=True)
        apply_decrement(qc, shift_reg)

        qc.compose(build_abs_diff_circuit(q), qubits=[*i1, *i2, sign[0], anc[0]], inplace=True)
        qc.cx(sign[0], anc[0])
        qc.ch(anc[0], sign[0])
        apply_controlled_increment(qc, sign[0], shift_reg)
        qc.compose(
            build_threshold_circuit(q, threshold),
            qubits=[*i2, sign[0], anc[0], output[0]],
            inplace=True,
        )
        return qc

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

    grad_circ = build_directional_gradient_circuit(
        arr, direction=direction, num_intensity_bits=q, compressed=compressed
    )
    qc.compose(
        grad_circ,
        qubits=[*x_reg, *y_reg, *i1, *i2, *grad, sign[0], carry[0]],
        inplace=True,
    )

    shift_gate = build_edge_shift_circuit(
        arr,
        direction=direction,
        num_intensity_bits=q,
        reencode_intensity=True,
        compressed=compressed,
    ).to_gate(label=f"Shift_{direction.upper()}")
    qc.append(shift_gate, [*x_reg, *y_reg, *i1, sign[0], a[0]])

    thresh_gate = build_threshold_circuit(q, threshold).to_gate(
        label=f"Threshold(>{threshold})"
    )
    qc.append(thresh_gate, [*grad, sign[0], a[0], output[0]])

    return qc