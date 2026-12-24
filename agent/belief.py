"""Hidden state space and belief update.

This module implements the one human-reasoning function we chose for
the MVP: "change a belief after new evidence." Every observation
updates a probability distribution over the hidden state instead of
triggering a hard if/else rule directly. This is the smallest testable
version of the accrual-failure-detector idea.

ASSUMPTION FLAG: the likelihood table below (OBSERVATION_LIKELIHOOD) is
hand-picked to be directionally reasonable, not measured from real
NFS-Ganesha / SMB / S3 traffic. Treat these numbers as placeholders to
calibrate against real latency/response data before trusting the agent's
output.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class HiddenState(str, Enum):
    HEALTHY = "Healthy"
    DEGRADED = "Degraded"
    HUNG = "Hung"
    FAILED = "Failed"


ALL_STATES = tuple(HiddenState)


class Observation(str, Enum):
    """What a single probe (or OS-level check) can report.

    SUCCESS_FAST / SUCCESS_SLOW are relative to a per-process latency
    threshold, because one global timeout is wrong across protocols.
    """

    SUCCESS_FAST = "success_fast"
    SUCCESS_SLOW = "success_slow"
    TIMEOUT = "timeout"
    ERROR_REFUSED = "error_refused"      # e.g. connection refused / RST
    OS_PROC_ALIVE = "os_proc_alive"      # PID exists, not zombie/D-state
    OS_PROC_DEAD = "os_proc_dead"        # PID missing or zombie
    OS_PROC_BLOCKED = "os_proc_blocked"  # D-state (uninterruptible I/O) or stopped
    ERROR_RESPONSE = "error_response"    # answered, but with an error or garbage
    INCONCLUSIVE = "inconclusive"        # the probe itself could not run


# P(observation | hidden state) — hand-picked placeholder likelihoods.
# Rows must sum to 1.0 across states for a given observation is NOT
# required (this is P(obs|state), not P(state|obs)); each state's row
# across observations does not need to sum to 1 either. What matters is
# internal consistency: higher likelihood for observations that state
# would plausibly produce.
OBSERVATION_LIKELIHOOD: dict[Observation, dict[HiddenState, float]] = {
    Observation.SUCCESS_FAST: {
        HiddenState.HEALTHY: 0.95,
        HiddenState.DEGRADED: 0.20,
        HiddenState.HUNG: 0.01,
        HiddenState.FAILED: 0.01,
    },
    Observation.SUCCESS_SLOW: {
        HiddenState.HEALTHY: 0.05,
        HiddenState.DEGRADED: 0.70,
        HiddenState.HUNG: 0.05,
        HiddenState.FAILED: 0.01,
    },
    Observation.TIMEOUT: {
        HiddenState.HEALTHY: 0.02,
        HiddenState.DEGRADED: 0.15,
        HiddenState.HUNG: 0.85,
        HiddenState.FAILED: 0.30,
    },
    Observation.ERROR_REFUSED: {
        HiddenState.HEALTHY: 0.01,
        HiddenState.DEGRADED: 0.05,
        HiddenState.HUNG: 0.05,
        HiddenState.FAILED: 0.90,
    },
    Observation.OS_PROC_ALIVE: {
        HiddenState.HEALTHY: 0.9,
        HiddenState.DEGRADED: 0.9,
        HiddenState.HUNG: 0.9,
        HiddenState.FAILED: 0.05,
    },
    Observation.OS_PROC_DEAD: {
        HiddenState.HEALTHY: 0.01,
        HiddenState.DEGRADED: 0.01,
        HiddenState.HUNG: 0.05,
        HiddenState.FAILED: 0.95,
    },
    Observation.OS_PROC_BLOCKED: {
        HiddenState.HEALTHY: 0.05,
        HiddenState.DEGRADED: 0.15,
        HiddenState.HUNG: 0.60,
        HiddenState.FAILED: 0.05,
    },
    Observation.ERROR_RESPONSE: {
        HiddenState.HEALTHY: 0.02,
        HiddenState.DEGRADED: 0.60,
        HiddenState.HUNG: 0.05,
        HiddenState.FAILED: 0.20,
    },
    # Says nothing about the target, so it must not move the belief.
    # monitor.py escalates separately when it stays blind for too long.
    Observation.INCONCLUSIVE: {s: 0.5 for s in HiddenState},
}


def uniform_prior() -> dict[HiddenState, float]:
    n = len(ALL_STATES)
    return {s: 1.0 / n for s in ALL_STATES}


def informative_prior() -> dict[HiddenState, float]:
    """Reasonable starting belief: most processes are healthy most of the time."""
    return {
        HiddenState.HEALTHY: 0.85,
        HiddenState.DEGRADED: 0.10,
        HiddenState.HUNG: 0.03,
        HiddenState.FAILED: 0.02,
    }


# Floor applied after every update so no state's probability can be
# crushed to ~0 by a run of confident observations. Without this, a
# long healthy streak can make the belief unable to react quickly
# enough to a real hang immediately afterward (verified empirically
# in demo.py — a documented MVP finding, not a hypothetical). This is
# a crude stand-in for a proper forgetting/decay factor; see README
# "Known limitations."
MIN_STATE_PROB = 0.01


@dataclass
class Belief:
    """Probability distribution over HiddenState. Always normalized."""

    probs: dict[HiddenState, float]

    @classmethod
    def start(cls) -> "Belief":
        return cls(informative_prior())

    def update(self, observation: Observation) -> "Belief":
        """Bayesian-style update: belief_new[s] ∝ belief_old[s] * P(obs|s).

        This is the "change a belief after new evidence" function.
        Pure function — returns a new Belief, does not mutate.
        A minimum-probability floor is applied afterward so historical
        confidence can never fully lock out a state (see MIN_STATE_PROB).
        """
        likelihood = OBSERVATION_LIKELIHOOD[observation]
        raw = {s: self.probs[s] * likelihood[s] for s in ALL_STATES}
        total = sum(raw.values())
        if total <= 0:
            # Numerical edge case: observation was ~impossible under every
            # state in the current belief. Fall back to uniform rather than
            # divide by zero, and let the next observation correct it.
            return Belief(uniform_prior())
        normalized = {s: v / total for s, v in raw.items()}

        floored = {s: max(p, MIN_STATE_PROB) for s, p in normalized.items()}
        floored_total = sum(floored.values())
        final = {s: v / floored_total for s, v in floored.items()}
        return Belief(final)

    def most_likely(self) -> tuple[HiddenState, float]:
        state = max(self.probs, key=self.probs.get)
        return state, self.probs[state]

    def p(self, state: HiddenState) -> float:
        return self.probs[state]

    def as_dict(self) -> dict[str, float]:
        return {s.value: round(p, 4) for s, p in self.probs.items()}
