# This code is part of Cqlib.
#
# (C) Copyright China Telecom Quantum Group 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

r"""Twirled readout error extinction.

TREX estimates the ideal expectation value of an observable without ever
building a readout confusion matrix. Immediately before the measurement a
random bit flip is selected for each qubit and undone on its recorded bit.
Averaging over the twirls diagonalizes a stationary readout channel on
Z parities. Calibration on the same qubits in the all-zero state estimates
the attenuation of each parity, including under correlated readout noise.

Classical bit flips recover each Pauli parity; each Pauli term then uses its
own calibration attenuation. No independent-qubit noise model is assumed.
For R twirls, K Pauli terms, n qubits and at most M occupied count bins per
circuit, classical parity processing takes O(R K M n) work and distribution
storage takes O(R M n). Equal per-circuit shot counts S require 2 R S shots.
These costs exclude circuit construction and backend execution. No dense
readout matrix is constructed.

:func:`construct_circuits` builds the twirled and calibration circuits and
:func:`combine_results` turns their counts into the mitigated value; the two
are independent. :func:`execute_with_trex` and :func:`trex_executor`
orchestrate them on an executor.

References
----------
[1] E. van den Berg, Z. K. Minev, and K. Temme, "Model-free readout-error mitigation for
    quantum expectation values," Physical Review A 105, 032620, 2022. arXiv:2012.09738.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import sqrt

import numpy as np
from cqlib import Circuit
from cqlib.circuit import StandardGate, ValueOperation
from cqlib.device import ExecutionResult
from cqlib.qis import Hamiltonian, PauliString, Phase

from ...protocols import (
    Estimator,
    EstimatorRequest,
    EstimatorResult,
    SamplerRequest,
    spawn_seeds,
)
from ...protocols.state_preparation import StatePreparation
from .._circuits import bind_request_circuit, build_estimator_request, rebuild
from ..core import QemExecutor
from .rem import _validate_z_diagonal

# A bit of one in the twirl table puts this Pauli on the qubit before the
# measurement. Both X and Y flip the recorded Z-basis bit, so either axis
# serves as the twirl; X is used by default and the choice is statistically
# invisible from the Z-basis readout.
_TWIRL_PAULI = StandardGate.X

# Numerical guard in addition to the finite-shot resolution check.
_CALIBRATION_FLOOR = 1.0e-10


def construct_circuits(
    circuit: Circuit,
    /,
    *,
    num_randomizations: int = 32,
    seed: int | None = None,
) -> list[Circuit]:
    r"""Build the twirled and calibration circuits for one measurement.

    The returned list holds ``num_randomizations`` twirled copies of
    ``circuit`` followed by ``num_randomizations`` calibration circuits, so it
    is twice as long as the number of randomizations. The twirled copy and the
    calibration circuit at offsets ``i`` and ``i + num_randomizations`` share
    the Pauli draw of randomization ``i``: the first is ``circuit`` with a
    Pauli on every qubit whose randomization bit is one, and the second is the
    same draw applied to the all-zero state.

    The Pauli bits are drawn afresh from ``seed`` on every call. A caller that
    wants to recombine through :func:`combine_results` must therefore reproduce
    the same draw by passing the same ``seed``; the orchestrators in this
    module draw the table once and thread it through both stages instead, so
    they never depend on reproduction.

    Args:
        circuit: Circuit whose expectation value is to be mitigated.
        num_randomizations: Number of independent twirls to build, at least one.
        seed: Seed of the twirl draw, or ``None`` for a fresh draw.

    Returns:
        ``num_randomizations`` twirled circuits followed by
            ``num_randomizations`` calibration circuits.

    Raises:
        TypeError: If ``num_randomizations`` is not an integer, or if ``seed`` is neither
            an integer nor ``None``.
        ValueError: If ``num_randomizations`` is below one.

    """
    _validate_num_randomizations(num_randomizations)
    _validate_seed(seed)
    twirls = _draw_twirls(num_randomizations, circuit.num_qubits, seed)
    return _build_circuits(circuit, twirls, _TWIRL_PAULI)


def combine_results(
    results: Sequence[ExecutionResult],
    twirls: Sequence[Sequence[int]],
    /,
    *,
    observable: Hamiltonian | PauliString,
) -> float:
    r"""Mitigated expectation value from the twirled and calibration counts.

    The estimate recombines the two stages of the method. Writing
    :math:`f_k(D)` for the expectation of the :math:`k`-th Pauli term on the
    recorded distribution of a circuit after its bits are flipped back by the
    twirl, the mitigated value is

    .. math::

        \widehat{\langle O \rangle} = \sum_k c_k\,
            \frac{\sum_{i=1}^{R} f_k(D_1, s_i)}{\sum_{i=1}^{R} f_k(D_0, s_i)},

    where :math:`R` is the number of randomizations, :math:`c_k` the
    coefficient of term :math:`k`, :math:`D_1` the twirled data circuit,
    :math:`D_0` the calibration circuit, and :math:`s_i` the Pauli draw of
    randomization :math:`i`. Each twirl has equal weight regardless of its
    shot count. For independent calibration shots, the mean parity has a
    conditional standard error bounded by :math:`\sqrt{\sum_i 1/n_i}/R`,
    where :math:`n_i` is the calibration shot count for draw :math:`i`.
    This guard measures shot resolution, not uncertainty across twirl draws.

    Args:
        results: Measured counts of the circuits returned by :func:`construct_circuits`,
            in that order: the ``R`` twirled results first, then the ``R``
            calibration results.
        twirls: The ``R`` per-randomization bit tables, each holding an integer
            zero or one per
            qubit, in the same order used to build the circuits.
        observable: Observable to estimate. It must be diagonal in the :math:`Z` basis,
            that is, a sum of :math:`Z` and identity products.

    Returns:
        Mitigated expectation value.

    Raises:
        TypeError: If an entry of ``results`` is not a :class:`cqlib.device.ExecutionResult`,
            or a twirl entry is not an integer (Python booleans are accepted).
        ValueError: If ``observable`` is not diagonal in the :math:`Z` basis, if ``twirls``
            is empty or a row has the wrong width, or if ``results`` does not hold
            exactly two entries per twirl, a twirl entry is outside {0, 1},
            or if a calibration mean is unresolved
            at the shot resolution or numerical floor.

    """
    _validate_z_diagonal(observable)
    num_randomizations = len(twirls)
    if num_randomizations < 1:
        raise ValueError("trex needs at least one randomization to recombine.")
    if len(results) != 2 * num_randomizations:
        raise ValueError(
            "trex needs one twirled and one calibration result per "
            f"randomization, so {2 * num_randomizations} results in total, "
            f"but got {len(results)}."
        )
    for result in results:
        if not isinstance(result, ExecutionResult):
            raise TypeError("results must contain cqlib.device.ExecutionResult values")

    hamiltonian = _as_hamiltonian(observable)
    num_qubits = hamiltonian.num_qubits
    _validate_twirls(twirls, num_qubits)

    # The twirl only relabels computational-basis outcomes, so a single all-Z
    # measurement basis serves every diagonal term of the observable.
    measurement = PauliString.from_str("Z" * num_qubits)
    twirled_distributions = [
        _xor_distribution(results[i], twirls[i], num_qubits)
        for i in range(num_randomizations)
    ]
    calibration_distributions = [
        _xor_distribution(results[num_randomizations + i], twirls[i], num_qubits)
        for i in range(num_randomizations)
    ]

    calibration_resolution = (
        sqrt(sum(1.0 / result.shots for result in results[num_randomizations:]))
        / num_randomizations
    )
    total = 0.0j
    for pauli, coefficient in hamiltonian.terms:
        # The measurement carries the bare Pauli, so its expectation is the
        # readout parity alone; the term's overall sign is applied once below,
        # folded into the scalar weight, so no sign is counted twice.
        bare = pauli.copy()
        bare.phase = Phase.plus()
        single = Hamiltonian.from_pauli(bare)
        scalar = complex(coefficient) * complex(pauli.phase.to_complex())
        if scalar == 0:
            continue
        if bare.z_mask == 0:
            total += scalar
            continue
        calibration_mean = (
            sum(
                single.expectation_probs([(measurement, distribution)])
                for distribution in calibration_distributions
            )
            / num_randomizations
        )
        threshold = max(_CALIBRATION_FLOOR, calibration_resolution)
        if abs(calibration_mean) <= threshold:
            raise ValueError(
                f"Unresolved T-REx calibration for {bare}: "
                f"|mean|={abs(calibration_mean):.6g}, threshold={threshold:.6g}."
            )
        data_mean = (
            sum(
                single.expectation_probs([(measurement, distribution)])
                for distribution in twirled_distributions
            )
            / num_randomizations
        )
        total += scalar * data_mean / calibration_mean
    return float(total.real)


def execute_with_trex(
    circuit: StatePreparation | Circuit,
    executor: QemExecutor,
    observable: Hamiltonian | PauliString,
    /,
    *,
    shots: int,
    num_randomizations: int = 32,
    seed: int | None = None,
    parameter_bindings: Mapping[str, float] | None = None,
    prefix: str = "qem",
) -> float:
    r"""Estimate one observable on ``circuit`` with readout twirling.

    This is the immediate form of :func:`trex_executor`. The same task
    can be evaluated by calling ``run()`` on that executor.

    Args:
        circuit: State-preparation component or circuit to evaluate.
        executor: Execution backend supplying the sampling surface.
        observable: Observable to estimate. It must be diagonal in the :math:`Z` basis.
        shots: Shot count for every twirled and calibration circuit.
        num_randomizations: Number of independent twirls to average over.
        seed: Seed of the twirl draw and the measurements, or ``None`` for fresh
            randomness.
        parameter_bindings: Finite values covering exactly all active symbols.
            Values are bound before circuit transformations; None requires no symbols.
        prefix: Build prefix for a preparation component, defaulting to ``qem``;
            existing Circuit symbols keep their names.

    Returns:
        Mitigated expectation value.

    Raises:
        TypeError: If an input or configuration argument has the wrong type.
        ValueError: If bindings are non-finite or do not cover active symbols exactly,
            or if ``shots`` or ``num_randomizations`` is below one, or if
            ``observable`` is not diagonal in the :math:`Z` basis.
    """
    wrapped = trex_executor(
        executor,
        shots=shots,
        num_randomizations=num_randomizations,
        seed=seed,
    )
    request = build_estimator_request(
        circuit,
        observable,
        shots=shots,
        parameter_bindings=parameter_bindings,
        prefix=prefix,
    )
    return wrapped.estimate([request])[0].expectation


def trex_executor(
    executor: QemExecutor,
    /,
    *,
    shots: int,
    num_randomizations: int = 32,
    seed: int | None = None,
) -> QemExecutor:
    r"""Return an executor with readout twirling applied.

    The returned executor keeps the wrapped executor's sampling surface and
    caching flag, so readout twirling can be chained on top of another
    technique. Readout twirling consumes counts and produces an expectation
    value, so it replaces the expectation surface while leaving sampling
    untouched.

    Args:
        executor: Execution backend to wrap.
        shots: Shot count bound to every twirled and calibration circuit.
        num_randomizations: Number of independent twirls averaged for every request.
        seed: Seed of the twirl draw and the measurements, or ``None`` to defer to
            the request's own seed.

    Returns:
        Executor whose expectation surface applies readout twirling.

    Raises:
        TypeError: If ``shots`` or ``num_randomizations`` is not an integer, or if
            ``seed`` is neither an integer nor ``None``.
        ValueError: If ``shots`` or ``num_randomizations`` is below one.

    """
    estimator = _TrexEstimator(
        executor,
        shots=shots,
        num_randomizations=num_randomizations,
        seed=seed,
    )
    return QemExecutor(
        estimator=estimator,
        sampler=executor.sampler,
        use_cache=executor.use_cache,
    )


class _TrexEstimator(Estimator):
    r"""Expectation surface that twirls the readout and divides by calibration.

    Args:
        executor: Execution backend supplying the sampling surface.
        shots: Shot count bound to every twirled and calibration circuit.
        num_randomizations: Number of independent twirls averaged for every request.
        seed: Seed of the twirl draw and the measurements, or ``None`` to defer to
            the request's own seed.

    """

    __slots__ = ("_executor", "_num_randomizations", "_seed", "_shots")

    _executor: QemExecutor
    _num_randomizations: int
    _seed: int | None
    _shots: int

    def __init__(
        self,
        executor: QemExecutor,
        /,
        *,
        shots: int,
        num_randomizations: int,
        seed: int | None,
    ) -> None:
        _validate_shots(shots)
        _validate_num_randomizations(num_randomizations)
        _validate_seed(seed)
        self._executor = executor
        self._shots = shots
        self._num_randomizations = num_randomizations
        self._seed = seed

    def run(
        self,
        requests: Sequence[EstimatorRequest],
        /,
    ) -> list[EstimatorResult]:
        r"""Mitigate every request and return results in input order."""
        return [self._mitigate(request) for request in requests]

    def _mitigate(self, request: EstimatorRequest) -> EstimatorResult:
        r"""Sample the twirled and calibration circuits and recombine."""
        bound_circuit = bind_request_circuit(request)
        # Reject a non-diagonal observable before spending any shots on it.
        _validate_z_diagonal(request.observable)
        num_qubits = bound_circuit.num_qubits
        seed = self._seed if self._seed is not None else request.seed
        # The table is drawn once and threaded through both stages, so the
        # circuits and the recombination always see the same twirl even when
        # the seed is None.
        twirls = _draw_twirls(self._num_randomizations, num_qubits, seed)
        circuits = _build_circuits(bound_circuit, twirls, _TWIRL_PAULI)
        # Each twirled and calibration circuit is sampled independently, so it
        # takes its own child seed while one run seed still reproduces the
        # whole randomized estimate.
        seeds = spawn_seeds(seed, len(circuits))
        results = self._executor.sample(
            [
                SamplerRequest(
                    circuit=circuit,
                    qubits=tuple(circuit.qubits),
                    shots=self._shots,
                    seed=seeds[index],
                )
                for index, circuit in enumerate(circuits)
            ]
        )
        value = combine_results(results, twirls.tolist(), observable=request.observable)
        return EstimatorResult(expectation=value)


def _build_circuits(
    circuit: Circuit,
    twirls: Sequence[Sequence[int]] | np.ndarray,
    twirl_pauli: StandardGate,
) -> list[Circuit]:
    r"""Build the twirled circuits followed by the calibration circuits.

    Args:
        circuit: Circuit whose expectation value is to be mitigated.
        twirls: Per-randomization bit tables, each holding one bit per qubit.
        twirl_pauli: Pauli placed on every qubit whose twirl bit is one.

    Returns:
        One twirled copy and one calibration circuit per twirl, twirled
            circuits first.

    """
    num_qubits = circuit.num_qubits
    twirled = [_apply_twirl(circuit, row, num_qubits, twirl_pauli) for row in twirls]
    # A calibration circuit is the same twirl applied to the all-zero state, so
    # the readout error can be read off without any state preparation.
    zero_state = Circuit.from_operations(list(circuit.qubits), [])
    calibration = [
        _apply_twirl(zero_state, row, num_qubits, twirl_pauli) for row in twirls
    ]
    return [*twirled, *calibration]


def _apply_twirl(
    circuit: Circuit,
    row: Sequence[int],
    num_qubits: int,
    twirl_pauli: StandardGate,
) -> Circuit:
    r"""Append one Pauli per set twirl bit, keeping the circuit's global phase.

    Args:
        circuit: Circuit receiving the Paulis.
        row: One bit per qubit; a set bit puts ``twirl_pauli`` on that qubit.
        num_qubits: Number of qubits in ``row`` and in ``circuit``.
        twirl_pauli: Pauli placed on every qubit whose twirl bit is one.

    Returns:
        The rebuilt circuit with the twirl Paulis appended.

    """
    paulis: list[ValueOperation] = []
    for qubit in range(num_qubits):
        if int(row[qubit]) == 1:
            paulis.append(
                ValueOperation.from_standard_gate(twirl_pauli, [circuit.qubits[qubit]])
            )
    return rebuild(circuit, [*circuit.operations, *paulis])


def _draw_twirls(
    num_randomizations: int,
    num_qubits: int,
    seed: int | None,
) -> np.ndarray:
    r"""Draw one independent twirl bit per qubit per randomization.

    Args:
        num_randomizations: Number of randomizations, one row per twirl.
        num_qubits: Number of qubits, one column per qubit.
        seed: Seed of the draw, or ``None`` for entropy.

    Returns:
        An integer array of shape ``(num_randomizations, num_qubits)`` holding
            zeros and ones.

    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(num_randomizations, num_qubits))


def _xor_distribution(
    result: ExecutionResult,
    row: Sequence[int],
    num_qubits: int,
) -> dict[str, float]:
    r"""Flip the recorded bitstring of every set twirl bit and normalise.

    Args:
        result: Sampled counts whose bitstrings are as wide as the circuit.
        row: One bit per qubit; a set bit flips that qubit's recorded bit.
        num_qubits: Width of the recorded bitstrings.

    Returns:
        The measured distribution after the classical un-twirl, keyed by
            little-endian bitstring.

    """
    # cqlib bitstrings are little-endian, so qubit q is bit q of the integer
    # value of the bitstring and the whole flip is one XOR with a bit mask.
    mask = 0
    for qubit in range(num_qubits):
        if int(row[qubit]) == 1:
            mask |= 1 << qubit

    shots = result.shots
    distribution: dict[str, float] = {}
    for bitstring, count in result.counts.items():
        index = int(bitstring, 2) ^ mask
        key = format(index, f"0{num_qubits}b")
        distribution[key] = distribution.get(key, 0.0) + count / shots
    return distribution


def _as_hamiltonian(observable: Hamiltonian | PauliString, /) -> Hamiltonian:
    r"""Wrap a bare Pauli string so every observable shares one code path."""
    if isinstance(observable, PauliString):
        return Hamiltonian.from_pauli(observable)
    return observable


def _validate_twirls(twirls: Sequence[Sequence[int]], num_qubits: int) -> None:
    r"""Validate a readout-twirl table."""
    for row in twirls:
        if len(row) != num_qubits:
            raise ValueError(
                "every twirl row must hold one bit per qubit, so "
                f"{num_qubits} bits, but got {len(row)}."
            )
        for bit in row:
            if not isinstance(bit, (int, np.integer)):
                raise TypeError("twirl entries must be integer zeros or ones")
            if bit not in (0, 1):
                raise ValueError("twirl entries must be zero or one")


def _validate_num_randomizations(num_randomizations: int, /) -> None:
    r"""Validate a positive randomization count."""
    if isinstance(num_randomizations, bool) or not isinstance(num_randomizations, int):
        raise TypeError("num_randomizations must be an integer")
    if num_randomizations < 1:
        raise ValueError(
            f"num_randomizations must be at least one, but was {num_randomizations!r}."
        )


def _validate_shots(shots: int, /) -> None:
    r"""Validate a positive shot count."""
    if isinstance(shots, bool) or not isinstance(shots, int):
        raise TypeError("shots must be an integer")
    if shots < 1:
        raise ValueError(f"shots must be at least one, but was {shots!r}.")


def _validate_seed(seed: int | None, /) -> None:
    r"""Validate an optional random seed."""
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer or None")
    if seed < 0:
        raise ValueError("seed must be non-negative")
