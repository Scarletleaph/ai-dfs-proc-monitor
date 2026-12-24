import unittest

from agent.belief import Belief, HiddenState, Observation
from agent.policy import Action, choose_action
from agent.core import ProcessMonitorAgent
from agent.probes import ProbeResult


class TestBelief(unittest.TestCase):
    def test_starts_healthy_biased(self):
        b = Belief.start()
        state, _ = b.most_likely()
        self.assertEqual(state, HiddenState.HEALTHY)

    def test_repeated_success_increases_healthy_confidence(self):
        b = Belief.start()
        for _ in range(5):
            b = b.update(Observation.SUCCESS_FAST)
        self.assertGreater(b.p(HiddenState.HEALTHY), 0.9)

    def test_repeated_timeout_shifts_toward_hung(self):
        b = Belief.start()
        for _ in range(5):
            b = b.update(Observation.TIMEOUT)
        state, _ = b.most_likely()
        self.assertEqual(state, HiddenState.HUNG)

    def test_error_refused_shifts_toward_failed(self):
        b = Belief.start()
        for _ in range(5):
            b = b.update(Observation.ERROR_REFUSED)
        state, _ = b.most_likely()
        self.assertEqual(state, HiddenState.FAILED)

    def test_belief_always_normalized(self):
        b = Belief.start().update(Observation.TIMEOUT)
        self.assertAlmostEqual(sum(b.probs.values()), 1.0, places=6)


class TestPolicy(unittest.TestCase):
    def test_confident_healthy_waits(self):
        b = Belief({HiddenState.HEALTHY: 0.95, HiddenState.DEGRADED: 0.03,
                     HiddenState.HUNG: 0.01, HiddenState.FAILED: 0.01})
        self.assertEqual(choose_action(b, 0), Action.WAIT)

    def test_confident_bad_state_escalates(self):
        b = Belief({HiddenState.HEALTHY: 0.1, HiddenState.DEGRADED: 0.1,
                     HiddenState.HUNG: 0.6, HiddenState.FAILED: 0.2})
        self.assertEqual(choose_action(b, 0), Action.SEND_TO_HUMAN)

    def test_ambiguous_belief_gathers_evidence_then_escalates(self):
        b = Belief({HiddenState.HEALTHY: 0.4, HiddenState.DEGRADED: 0.3,
                     HiddenState.HUNG: 0.2, HiddenState.FAILED: 0.1})
        self.assertEqual(choose_action(b, 0), Action.GET_MORE_EVIDENCE)
        self.assertEqual(choose_action(b, 1), Action.GET_MORE_EVIDENCE)
        self.assertEqual(choose_action(b, 2), Action.GET_MORE_EVIDENCE)
        # never stalls forever
        self.assertEqual(choose_action(b, 3), Action.SEND_TO_HUMAN)


class TestAgentLoop(unittest.TestCase):
    def test_sustained_timeouts_lead_to_escalation(self):
        agent = ProcessMonitorAgent("test-proc", feedback_log_path="/tmp/test_feedback.jsonl")
        action = Action.WAIT
        for _ in range(10):
            action = agent.observe(ProbeResult(Observation.TIMEOUT, None))
            if action == Action.SEND_TO_HUMAN:
                break
        self.assertEqual(action, Action.SEND_TO_HUMAN)

    def test_feedback_is_logged(self):
        import json
        path = "/tmp/test_feedback2.jsonl"
        agent = ProcessMonitorAgent("test-proc2", feedback_log_path=path)
        agent.observe(ProbeResult(Observation.TIMEOUT, None))
        agent.record_feedback(HiddenState.HUNG, note="unit test")
        with open(path) as f:
            last_line = f.readlines()[-1]
        record = json.loads(last_line)
        self.assertEqual(record["true_state"], "Hung")


if __name__ == "__main__":
    unittest.main()
