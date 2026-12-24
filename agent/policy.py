"""Policy: rule that maps a Belief -> Action.

Deliberately a plain threshold rule, not ML, per the MVP design:
the core mechanism worth testing is the belief update (belief.py),
not a learned policy. Thresholds are placeholders — flag as untuned.
"""

from __future__ import annotations

from enum import Enum

from .belief import Belief, HiddenState

# Untuned placeholders — calibrate against labeled feedback data.
HEALTHY_CONFIDENCE_THRESHOLD = 0.90
BAD_STATE_CONFIDENCE_THRESHOLD = 0.70
MAX_EVIDENCE_GATHERING_ATTEMPTS = 3


class Action(str, Enum):
    WAIT = "wait"
    GET_MORE_EVIDENCE = "get_more_evidence"
    SEND_TO_HUMAN = "send_to_human"
    # ACT (auto-restart/failover), ASK_A_QUESTION, and REFUSE are in the
    # design's possible-action list but out of scope for this MVP —
    # see README "Scope" section for why.


def choose_action(belief: Belief, evidence_attempts: int) -> Action:
    """Threshold policy.

    if P(Healthy) > 0.9:            WAIT
    elif P(Hung)+P(Failed) > 0.7:   SEND_TO_HUMAN
    elif attempts < 3:              GET_MORE_EVIDENCE
    else:                           SEND_TO_HUMAN   # uncertainty timeout
    """
    if belief.p(HiddenState.HEALTHY) > HEALTHY_CONFIDENCE_THRESHOLD:
        return Action.WAIT

    bad = belief.p(HiddenState.HUNG) + belief.p(HiddenState.FAILED)
    if bad > BAD_STATE_CONFIDENCE_THRESHOLD:
        return Action.SEND_TO_HUMAN

    if evidence_attempts < MAX_EVIDENCE_GATHERING_ATTEMPTS:
        return Action.GET_MORE_EVIDENCE

    # Never stall forever on ambiguous belief.
    return Action.SEND_TO_HUMAN
