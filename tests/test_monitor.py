"""End-to-end: real sockets, a real process, really frozen with SIGSTOP."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from agent.belief import Observation
from agent.policy import Action
from agent.probes import (DNSProbe, HTTPProbe, NFSProbe, OSCheck, ProbeResult,
                          TCPProbe)
from monitor import Monitor

SERVER = r'''
import socket, struct, sys, threading
kind = sys.argv[1]
s = socket.socket(type=socket.SOCK_DGRAM if kind == "dns" else socket.SOCK_STREAM)
s.bind(("127.0.0.1", 0))
if kind != "dns": s.listen(16)
print(s.getsockname()[1], flush=True)
while True:
    if kind == "dns":
        q, a = s.recvfrom(4096); s.sendto(q[:2] + b"\x81\x80" + q[4:], a); continue
    c, _ = s.accept()
    d = c.recv(4096)
    if not d: pass
    elif kind == "nfs": c.sendall(struct.pack(">I", 0x80000018) + d[4:8] + struct.pack(">5I", 1, 0, 0, 0, 0))
    elif kind == "http": c.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
    elif kind == "http500": c.sendall(b"HTTP/1.1 503 Busy\r\n\r\n")
    c.close()
'''
PROBES = {"nfs": NFSProbe, "dns": DNSProbe, "http": HTTPProbe}


class Scripted:
    def __init__(self, *obs):
        self.obs = list(obs)

    def probe(self):
        return ProbeResult(self.obs.pop(0) if len(self.obs) > 1 else self.obs[0], 1.0)


class TestMonitor(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.log = os.path.join(self.dir.name, "i.jsonl")

    def serve(self, kind):
        p = subprocess.Popen([sys.executable, "-c", SERVER, kind],
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p, int(p.stdout.readline())

    def monitor(self, probe, **kw):
        return Monitor("t", probe, log_path=self.log, recheck_s=0, **kw)

    def events(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [(r["event"], r.get("state")) for r in map(json.loads, f)]

    def test_hang_then_recovery_then_crash(self):
        for kind, cls in PROBES.items():
            with self.subTest(kind):
                if os.path.exists(self.log):
                    os.remove(self.log)
                proc, port = self.serve(kind)
                m = self.monitor(cls("127.0.0.1", port, timeout_s=0.2),
                                 os_check=OSCheck(proc.pid))
                for _ in range(5):
                    self.assertEqual(m.step(), Action.WAIT)
                proc.send_signal(signal.SIGSTOP)
                time.sleep(0.05)
                for _ in range(3):
                    m.step()
                self.assertEqual(self.events(), [("escalated", "Hung")])
                proc.send_signal(signal.SIGCONT)
                for _ in range(5):
                    m.step()
                self.assertEqual(self.events()[1:], [("recovered", None)])
                proc.kill()
                proc.wait()
                m.step()
                self.assertEqual(self.events()[2:], [("escalated", "Failed")])

    def test_tcp_connect_cannot_see_a_hang(self):
        proc, port = self.serve("nfs")
        proc.send_signal(signal.SIGSTOP)
        self.assertEqual(TCPProbe("127.0.0.1", port).probe().observation,
                         Observation.SUCCESS_FAST)
        self.assertEqual(NFSProbe("127.0.0.1", port, timeout_s=0.2).probe().observation,
                         Observation.TIMEOUT)

    def test_http_5xx_and_wrong_protocol_are_error_responses(self):
        _, port = self.serve("http500")
        for cls in (HTTPProbe, NFSProbe):
            self.assertEqual(cls("127.0.0.1", port).probe().observation,
                             Observation.ERROR_RESPONSE)

    def test_one_lost_reply_does_not_page(self):
        ok = Observation.SUCCESS_FAST
        m = self.monitor(Scripted(ok, ok, ok, Observation.TIMEOUT, ok))
        for _ in range(8):
            m.step()
        self.assertEqual(self.events(), [])

    def test_worsening_pages_again(self):
        slow, dead = Observation.SUCCESS_SLOW, Observation.ERROR_REFUSED
        m = self.monitor(Scripted(*[slow] * 8, dead))
        for _ in range(12):
            m.step()
        self.assertEqual(self.events(), [("escalated", "Degraded"), ("escalated", "Failed")])

    def test_blind_probe_tells_a_human(self):
        m = self.monitor(Scripted(Observation.INCONCLUSIVE))
        for _ in range(5):
            m.step()
        self.assertEqual(self.events(), [("escalated", "Blind")])
        m.probe = Scripted(Observation.SUCCESS_FAST)
        m.step()
        self.assertEqual(self.events()[-1], ("recovered", None))

    def test_dead_webhook_does_not_stop_monitoring(self):
        m = self.monitor(Scripted(Observation.TIMEOUT), webhook="http://127.0.0.1:1/")
        self.assertEqual(m.step(), Action.SEND_TO_HUMAN)
        self.assertEqual(self.events(), [("escalated", "Hung")])


if __name__ == "__main__":
    unittest.main()
