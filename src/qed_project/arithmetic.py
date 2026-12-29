"""Quantum arithmetic primitives for NEQR edge detection.

Implements Cuccaro's Quantum Ripple-Carry Adder (QRCA), modular increment and
decrement operators (a† and a), and the exact absolute-value subtractor.
"""

from collections.abc import Sequence

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit


def apply_maj(qc: QuantumCircuit, c: Qubit, b: Qubit, a: Qubit) -> None:
    """Cuccaro Majority (MAJ) gate: |c, b, a> -> |c^a, b^a, MAJ(a, b, c)>."""
    qc.cx(a, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


def apply_uma(qc: QuantumCircuit, c: Qubit, b: Qubit, a: Qubit) -> None:
    """Cuccaro Unmajority-and-Add (UMA) gate: restores c and a, puts sum in b."""
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(c, b)


def apply_qrca(
    qc: QuantumCircuit,
    a: Sequence[Qubit],
    b: Sequence[Qubit],
    carry_in: Qubit,
    carry_out: Qubit | None = None,
) -> None:
    """In-place Cuccaro ripple-carry adder (little-endian: index 0 is LSB).

    Maps |a>|b>|carry_in>|carry_out> -> |a>|(a + b + carry_in) mod 2^q>|carry_in>|carry_out ^ c_q>.
    """
    q = len(a)
    if len(b) != q:
        raise ValueError(f"Registers a ({q}) and b ({len(b)}) must have equal length.")

    # Forward MAJ sweep to propagate carries
    apply_maj(qc, carry_in, b[0], a[0])
    for i in range(1, q):
        apply_maj(qc, a[i - 1], b[i], a[i])

    # Copy final carry-out if requested
    if carry_out is not None:
        qc.cx(a[q - 1], carry_out)

    # Reverse UMA sweep to compute sum bits in b and restore a and carry_in
    for i in range(q - 1, 0, -1):
        apply_uma(qc, a[i - 1], b[i], a[i])
    apply_uma(qc, carry_in, b[0], a[0])


def apply_increment(qc: QuantumCircuit, reg: Sequence[Qubit]) -> None:
    """Modular increment (+1 mod 2^n), i.e., the cyclic shift-up operator a†."""
    n = len(reg)
    for i in range(n - 1, 1, -1):
        qc.mcx(list(reg[:i]), reg[i])
    if n >= 2:
        qc.cx(reg[0], reg[1])
    if n >= 1:
        qc.x(reg[0])


def apply_decrement(qc: QuantumCircuit, reg: Sequence[Qubit]) -> None:
    """Modular decrement (-1 mod 2^n), i.e., the cyclic shift-down operator a."""
    n = len(reg)
    if n >= 1:
        qc.x(reg[0])
    if n >= 2:
        qc.cx(reg[0], reg[1])
    for i in range(2, n):
        qc.mcx(list(reg[:i]), reg[i])


def apply_controlled_s2c(qc: QuantumCircuit, control: Qubit, reg: Sequence[Qubit]) -> None:
    """Controlled two's complement: if control == |1>, maps |y> -> |-y mod 2^q>."""
    q = len(reg)
    # Step 1: controlled bitwise NOT
    for qubit in reg:
        qc.cx(control, qubit)

    # Step 2: controlled +1 (MSB down to LSB)
    for i in range(q - 1, 0, -1):
        qc.mcx([control, *reg[:i]], reg[i])
    if q >= 1:
        qc.cx(control, reg[0])


def build_abs_diff_circuit(num_bits: int) -> QuantumCircuit:
    """Build the absolute-value subtraction circuit for q-bit unsigned intensities.

    Registers:
        i1    (q qubits): First intensity I(x, y); left unchanged at output.
        grad  (q qubits): Initialized to neighbor intensity I(x+1, y); overwritten
                          in-place with |I(x+1, y) - I(x, y)|.
        sign  (1 qubit):  Initialized to |0>; set to |1> if I(x, y) > I(x+1, y),
                          else |0>.
        carry (1 qubit):  Ancilla initialized to |0> and restored to |0>.
    """
    i1 = QuantumRegister(num_bits, "i1")
    grad = QuantumRegister(num_bits, "grad")
    sign = QuantumRegister(1, "sign")
    carry = QuantumRegister(1, "carry")

    qc = QuantumCircuit(i1, grad, sign, carry, name="AbsDiff")

    # Compute grad + (~i1) + 1 = 2^q + (I_2 - I_1)
    qc.x(i1)
    qc.x(carry[0])
    apply_qrca(qc, i1, grad, carry[0], carry_out=sign[0])

    # Uncompute temporary bit flips on i1 and carry
    qc.x(i1)
    qc.x(carry[0])

    # Flip carry-out so sign == 1 iff I_2 - I_1 < 0 (i.e., I_1 > I_2)
    qc.x(sign[0])

    # If negative (sign == 1), take two's complement to get |I_2 - I_1|
    apply_controlled_s2c(qc, sign[0], grad)

    return qc