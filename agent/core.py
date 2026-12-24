"""The agent loop. Ties Input -> Belief -> Policy -> Action -> Feedback.

Design mapping (see README for full template):
  Input      -> probe.probe() / os_check.check() results
  Hidden state -> agent.belief.HiddenState
  Belief     -> agent.belief.Belief (updated every observation)
  Action     -> agent.policy.Action
  Cost       -> agent.costs (offline scoring only, not used live)
  Policy     -> agent.policy.choose_action
  Feedback   -> ProcessMonitorAgent.record_feedback() -> JSONL log
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .belief import Belief, HiddenState, Observation
from .policy import Action, choose_action
from .probes import ProbeResult


@dataclass
class Case:
    """One episode of investigation for a single process, from first
    ambiguous signal through to a final action."""

    process_name: str
    belief: Belief = field(default_factory=Belief.start)
    evidence_attempts: int = 0
    history: list[dict] = field(default_factory=list)
    opened_at: float = field(default_factory=time.time)

    def apply(self, observation: Observation, latency_ms: float | None) -> Action:
        self.belief = self.belief.update(observation)
        action = choose_action(self.belief, self.evidence_attempts)
        self.history.append({
            "t": time.time(),
            "observation": observation.value,
            "latency_ms": latency_ms,
            "belief": self.belief.as_dict(),
            "action": action.value,
        })
        del self.history[:-50]  # a healthy process runs forever; memory must not
        if action == Action.GET_MORE_EVIDENCE:
            self.evidence_attempts += 1
        else:
            self.evidence_attempts = 0
        return action


class ProcessMonitorAgent:
    """Runs one process's monitoring loop and logs feedback for later
    evaluation (a labeled dataset)."""

    def __init__(self, process_name: str, feedback_log_path: str = "feedback_log.jsonl"):
        self.process_name = process_name
        self.case = Case(process_name=process_name)
        self.feedback_log_path = Path(feedback_log_path)

    def observe(self, probe_result: ProbeResult) -> Action:
        return self.case.apply(probe_result.observation, probe_result.latency_ms)

    def summary_for_human(self) -> str:
        """The evidence trail handed to on-call when action == SEND_TO_HUMAN.

        Deliberately plain string formatting for the MVP — no LLM call.
        The design doc suggests an LLM only at this step, to turn the
        evidence trail into prose; that is a clearly separated future
        enhancement (see README), not required for the MVP to be testable.
        """
        state, conf = self.case.belief.most_likely()
        lines = [
            f"Process: {self.process_name}",
            f"Most likely state: {state.value} (p={conf:.2f})",
            f"Full belief: {self.case.belief.as_dict()}",
            f"Evidence gathered this case: {len(self.case.history)} observation(s)",
            "Recent observations:",
        ]
        for h in self.case.history[-5:]:
            lines.append(
                f"  - {h['observation']} (latency={h['latency_ms']}) "
                f"-> belief={h['belief']} -> action={h['action']}"
            )
        return "\n".join(lines)

    def record_feedback(self, true_state: HiddenState, note: str = "") -> None:
        """Log the human-confirmed ground truth for this case.

        This is the Feedback step: new information after the action,
        appended to a durable file so it can be used to (a) evaluate
        policy precision/recall offline and (b) eventually recalibrate
        the likelihood table in belief.py. No online learning in the MVP.
        """
        record = {
            "process_name": self.process_name,
            "opened_at": self.case.opened_at,
            "closed_at": time.time(),
            "final_belief": self.case.belief.as_dict(),
            "final_action": (
                self.case.history[-1]["action"] if self.case.history else None
            ),
            "true_state": true_state.value,
            "note": note,
            "history": self.case.history,
        }
        with self.feedback_log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
