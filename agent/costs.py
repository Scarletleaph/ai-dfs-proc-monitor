"""Cost of each (action, true_state) outcome — for logging and offline
evaluation only. The MVP policy does not consume this table directly;
it is used by scripts that grade the agent against feedback/ground truth.

ASSUMPTION FLAG: these are illustrative relative weights, not measured
in real currency/downtime-minutes. Calibrate before using for real
decisions.
"""

from __future__ import annotations

from .belief import HiddenState

# cost[true_state][action_taken] — higher is worse.
COST_TABLE: dict[HiddenState, dict[str, float]] = {
    HiddenState.HEALTHY: {
        "wait": 0,
        "get_more_evidence": 1,
        "send_to_human": 5,   # wasted engineer time on a false alarm
    },
    HiddenState.DEGRADED: {
        "wait": 3,             # missed early warning
        "get_more_evidence": 1,
        "send_to_human": 4,
    },
    HiddenState.HUNG: {
        "wait": 50,            # undetected outage continues
        "get_more_evidence": 5,
        "send_to_human": 2,    # correct escalation
    },
    HiddenState.FAILED: {
        "wait": 100,           # worst case: undetected hard failure
        "get_more_evidence": 10,
        "send_to_human": 2,
    },
}


def cost_of(true_state: HiddenState, action: str) -> float:
    return COST_TABLE[true_state][action]
