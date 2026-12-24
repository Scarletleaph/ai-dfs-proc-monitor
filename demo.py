#!/usr/bin/env python3
"""Run the MVP agent against a simulated process.

Usage:
    python demo.py                      # default: flaky_then_hang scenario
    python demo.py --mode healthy
    python demo.py --mode failed
    python demo.py --mode degraded

No real infrastructure required — this exercises the full
Input -> Belief -> Policy -> Action -> Feedback loop against a
scriptable fake process (agent.probes.SimulatedProbe).
"""

from __future__ import annotations

import argparse
import time

from agent.core import ProcessMonitorAgent
from agent.belief import HiddenState
from agent.policy import Action
from agent.probes import SimulatedProbe, SimulatedOSCheck


def run(mode: str, steps: int, switch_after: int) -> None:
    probe = SimulatedProbe(mode=mode, switch_after=switch_after)
    os_check = SimulatedOSCheck(alive=True)
    agent = ProcessMonitorAgent(process_name=f"nfs-ganesha-demo[{mode}]",
                                 feedback_log_path="demo_feedback_log.jsonl")

    for step in range(1, steps + 1):
        result = probe.probe()
        action = agent.observe(result)
        belief = agent.case.belief.as_dict()
        print(f"[step {step:02d}] obs={result.observation.value:14s} "
              f"latency={str(result.latency_ms):>8s}  belief={belief}  "
              f"-> action={action.value}")

        if action == Action.GET_MORE_EVIDENCE:
            # Extra evidence source: OS-level check, per design.
            os_obs = os_check.check()
            action2 = agent.case.apply(os_obs, None)
            print(f"           [extra evidence] os_check={os_obs.value} "
                  f"-> action={action2.value}")
            action = action2

        if action == Action.SEND_TO_HUMAN:
            print("\n--- Escalating to human ---")
            print(agent.summary_for_human())
            print("--- end summary ---\n")
            # In the MVP there's no real human in the loop, so we simulate
            # feedback using the scenario's known true state. In production
            # this call happens after an actual human investigates.
            true_state = {
                "healthy": HiddenState.HEALTHY,
                "degraded": HiddenState.DEGRADED,
                "hung": HiddenState.HUNG,
                "failed": HiddenState.FAILED,
                "flaky_then_hang": HiddenState.HUNG,
            }[mode]
            agent.record_feedback(true_state, note="simulated feedback (demo.py)")
            print(f"Feedback recorded: true_state={true_state.value} "
                  f"-> logged to demo_feedback_log.jsonl\n")
            break

        time.sleep(0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="flaky_then_hang",
                         choices=["healthy", "degraded", "hung", "failed",
                                  "flaky_then_hang"])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--switch-after", type=int, default=5,
                         help="for flaky_then_hang: probe count before it hangs")
    args = parser.parse_args()
    run(args.mode, args.steps, args.switch_after)
