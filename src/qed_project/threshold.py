"""Quantum thresholding via the Fast Threshold Phase Oracle (FTPO) and QPA.

Implements Algorithm 1, Fig. 7, Fig. 8, and the Step 5 Threshold block of the
paper: marks gradient states satisfying |Delta I| > T using phase kickback with
a single output qubit.
"""

from collections.abc import Sequence

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit


def _validate_threshold(num_bits: int, threshold: int) -> None:
    if num_bits < 1:
        raise ValueError(f"num_bits must be >= 1, got {num_bits}.")
    max_val = (1 << num_bits) - 1
    if not (0 <= threshold <= max_val):
        raise ValueError(
            f"threshold must be in [0, {max_val}] for {num_bits}-bit intensities, "
            f"got {threshold}."
        )


def _apply_mcz(
    qc: QuantumCircuit,
    controls: Sequence[Qubit],
    target: Qubit,
) -> None:
    """Apply a multi-controlled Z gate on target controlled by controls."""
    if len(controls) == 0:
        qc.z(target)
    elif len(controls) == 1:
        qc.cz(controls[0], target)
    else:
        qc.h(target)
        qc.mcx(list(controls), target)
        qc.h(target)


def apply_ftpo(
    qc: QuantumCircuit,
    grad: Sequence[Qubit],
    threshold: int,
    extra_controls: Sequence[Qubit] = (),
) -> None:
    """Apply the Fast Threshold Phase Oracle (Algorithm 1) in-place.

    Flips the phase of computational basis states |s> satisfying s > threshold
    (little-endian: grad[0] is LSB, grad[-1] is MSB), optionally conditioned on
    all qubits in extra_controls being |1>.
    """
    q = len(grad)
    _validate_threshold(q, threshold)

    uncompute_qubits: list[Qubit] = []
    for i in range(q - 1, -1, -1):
        if ((threshold >> i) & 1) == 0:
            prefix_controls = [grad[j] for j in range(i + 1, q)]
            _apply_mcz(qc, [*extra_controls, *prefix_controls], grad[i])

            # Only flip grad[i] for prefix matching if a lower zero bit still needs it
            has_lower_zero = any(((threshold >> k) & 1) == 0 for k in range(i))
            if has_lower_zero:
                qc.x(grad[i])
                uncompute_qubits.append(grad[i])

    for qubit in reversed(uncompute_qubits):
        qc.x(qubit)


def build_ftpo_circuit(num_bits: int, threshold: int) -> QuantumCircuit:
    """Build the standalone Fast Threshold Phase Oracle (Fig. 7).

    Maps |s> -> -|s> if s > threshold, else |s>.
    """
    _validate_threshold(num_bits, threshold)
    grad = QuantumRegister(num_bits, "s")
    qc = QuantumCircuit(grad, name=f"FTPO(>{threshold})")
    apply_ftpo(qc, grad, threshold)
    return qc


def build_qpa_circuit(num_bits: int, threshold: int) -> QuantumCircuit:
    """Build the standalone Quantum Partitioning Algorithm (Fig. 8).

    Maps |grad>|output> -> |grad>|output ^ (grad > threshold)>.
    """
    _validate_threshold(num_bits, threshold)
    grad = QuantumRegister(num_bits, "grad")
    output = QuantumRegister(1, "output")
    qc = QuantumCircuit(grad, output, name=f"QPA(>{threshold})")

    qc.h(output[0])
    apply_ftpo(qc, grad, threshold, extra_controls=[output[0]])
    qc.h(output[0])
    return qc


def build_threshold_circuit(num_bits: int, threshold: int) -> QuantumCircuit:
    """Build the Step 5 Threshold block with Step 4 duplicate-pixel masking.

    Registers:
        grad   (q qubits): Gradient magnitude ||Delta I|>.
        sign   (1 qubit):  Sign qubit after direction-aware edge shifting.
        a      (1 qubit):  Shift ancilla (a1 for X, a2 for Y).
        output (1 qubit):  Flipped iff grad > threshold AND sign == a
                           (excluding unshifted duplicates at |sign=0, a=1>).
    """
    _validate_threshold(num_bits, threshold)
    grad = QuantumRegister(num_bits, "grad")
    sign = QuantumRegister(1, "sign")
    a = QuantumRegister(1, "a")
    output = QuantumRegister(1, "output")
    qc = QuantumCircuit(grad, sign, a, output, name=f"Threshold(>{threshold})")

    # Map valid candidates (sign == a) to a == |1> and excluded duplicates to a == |0>
    qc.cx(sign[0], a[0])
    qc.x(a[0])

    qc.h(output[0])
    apply_ftpo(qc, grad, threshold, extra_controls=[output[0], a[0]])
    qc.h(output[0])

    # Uncompute temporary mask on a
    qc.x(a[0])
    qc.cx(sign[0], a[0])
    return qc