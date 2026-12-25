"""End-to-end: real sockets, a real process, really frozen with SIGSTOP."""
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from agent.belief import Observation
from agent.policy import Action
from agent.probes import (DNSProbe, HTTPProbe, NFSFileProbe, NFSProbe, OSCheck,
                          ProbeResult, TCPProbe)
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

    def diagnose(self):
        return ""


class FakeNFS(threading.Thread):
    """Answers NULL always; holds lookups while .stuck. Counts lookups sent."""

    def __init__(self, status=2, done=3):
        super().__init__(daemon=True)
        self.status, self.done, self.stuck, self.lookups = status, done, False, 0
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.start()

    def run(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.reply, args=(conn,), daemon=True).start()

    def reply(self, conn):
        call = conn.recv(4096)
        body = struct.pack(">5I", 1, 0, 0, 0, 0)
        if struct.unpack_from(">I", call, 24)[0] == 1:
            self.lookups += 1
            while self.stuck:
                time.sleep(0.01)
            body += struct.pack(">3I", self.status, 0, self.done)
        msg = call[4:8] + body
        conn.sendall(struct.pack(">I", 0x80000000 | len(msg)) + msg)
        conn.close()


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

    def file_probe(self, srv, **kw):
        self.addCleanup(srv.sock.close)
        return NFSFileProbe("127.0.0.1", srv.port, export="/data", **{"timeout_s": 0.1, **kw})

    def test_stuck_filesystem_is_hung_while_null_answers(self):
        srv = FakeNFS()
        m = self.monitor(self.file_probe(srv))
        for _ in range(3):
            self.assertEqual(m.step(), Action.WAIT)
        srv.stuck = True
        for _ in range(4):
            m.step()
        self.assertEqual(self.events(), [("escalated", "Hung")])
        with open(self.log) as f:
            self.assertIn("NULL still answers", json.loads(f.readline())["detail"])
        self.assertEqual(srv.lookups, 4)  # 3 healthy + only one stuck
        srv.stuck = False
        time.sleep(0.05)
        for _ in range(4):
            m.step()
        self.assertEqual(self.events()[1:], [("recovered", None)])

    def test_late_reply_counts_as_slow(self):
        srv = FakeNFS()
        srv.stuck = True
        p = self.file_probe(srv, slow_threshold_s=0.05)
        self.assertEqual(p.probe().observation, Observation.TIMEOUT)
        srv.stuck = False
        self.assertEqual(p.probe().observation, Observation.SUCCESS_SLOW)
        self.assertEqual(p.probe().observation, Observation.SUCCESS_FAST)

    def test_nfs_status_mapping(self):
        for status, done, want in [
                (2, 3, Observation.SUCCESS_FAST),
                (2, 2, Observation.ERROR_RESPONSE),     # export itself missing
                (5, 3, Observation.ERROR_RESPONSE),     # I/O error
                (13, 3, Observation.INCONCLUSIVE)]:     # access denied
            with self.subTest(status=status, done=done):
                self.assertEqual(self.file_probe(FakeNFS(status, done)).probe().observation, want)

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
