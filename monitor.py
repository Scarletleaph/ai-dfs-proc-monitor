#!/usr/bin/env python3
"""Watch one real service and escalate to a human when it looks unhealthy.

    python3 monitor.py watch nfs  --host 10.0.0.5 --export /data
    python3 monitor.py watch dns  --host 10.0.0.2 --name example.com
    python3 monitor.py watch s3   --host s3.local --port 6001 --tls
    python3 monitor.py feedback <incident-id> Hung --note "FSAL deadlock"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from agent.belief import HiddenState, Observation
from agent.core import ProcessMonitorAgent
from agent.policy import Action
from agent.probes import DNSProbe, HTTPProbe, NFSFileProbe, NFSProbe, OSCheck, TCPProbe

PORTS = {"nfs": 2049, "dns": 53, "s3": 443, "tcp": None}
SEVERITY = {"Healthy": 0, "Blind": 1, "Degraded": 1, "Hung": 2, "Failed": 2}
BLIND_LIMIT = 3  # consecutive probes that could not run before telling a human


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Monitor:
    def __init__(self, name, probe, os_check=None, webhook=None,
                 log_path="incidents.jsonl", recheck_s=1.0):
        self.name = name
        self.probe = probe
        self.os_check = os_check
        self.webhook = webhook
        self.log_path = Path(log_path)
        self.recheck_s = recheck_s
        self.agent = ProcessMonitorAgent(name)
        self.incident = None     # id of the open incident
        self.paged_state = None  # worst state already sent to a human
        self.blind = 0

    def step(self) -> Action:
        """One check: probe, gather more evidence while unsure, act."""
        while True:
            result = self.probe.probe()
            action = self.agent.observe(result)
            log(f"{self.name} {result.observation.value} {result.latency_ms}ms "
                f"{self.agent.case.belief.as_dict()} -> {action.value}")

            if result.observation == Observation.INCONCLUSIVE:
                self.blind += 1
                if self.blind >= BLIND_LIMIT:
                    self._escalate("Blind")
                return action
            self.blind = 0

            if action == Action.GET_MORE_EVIDENCE and self.os_check:
                seen = self.os_check.check()
                action = self.agent.case.apply(seen, None)
                log(f"{self.name} {seen.value} -> {action.value}")

            if action == Action.GET_MORE_EVIDENCE:
                time.sleep(self.recheck_s)
                continue
            if action == Action.SEND_TO_HUMAN:
                self._escalate(self.agent.case.belief.most_likely()[0].value)
            elif self.incident:
                self._recover()
            return action

    def _escalate(self, state: str) -> None:
        # One page per incident, plus one more if it gets worse.
        if self.incident and SEVERITY[state] <= SEVERITY[self.paged_state]:
            return
        self.incident = self.incident or uuid.uuid4().hex[:8]
        self.paged_state = state
        summary = self.agent.summary_for_human()
        if state == "Blind":
            summary = ("The probe could not do its check (no route, name resolution, "
                       "or access denied). The target's state is unknown.\n" + summary)
        detail = self.probe.diagnose() if state == "Hung" else ""
        if detail:
            summary = detail + "\n" + summary
        self._write({"event": "escalated", "state": state, "detail": detail,
                     "belief": self.agent.case.belief.as_dict(),
                     "history": self.agent.case.history})
        self._notify(f"[{self.incident}] {self.name}: {state}\n{summary}")

    def _recover(self) -> None:
        self._write({"event": "recovered"})
        self._notify(f"[{self.incident}] {self.name}: recovered")
        self.incident = self.paged_state = None
        self.agent = ProcessMonitorAgent(self.name)

    def _write(self, record: dict) -> None:
        append(self.log_path, {"incident": self.incident, "t": time.time(),
                               "process": self.name, **record})

    def _notify(self, text: str) -> None:
        log("NOTIFY " + text)
        if not self.webhook:
            return
        req = urllib.request.Request(
            self.webhook, json.dumps({"text": text}).encode(),
            {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5).close()
        except (OSError, ValueError) as e:
            log(f"webhook failed, incident is still in {self.log_path}: {e}")


def append(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def build_probe(a):
    common = dict(host=a.host, port=a.port or PORTS[a.service],
                  timeout_s=a.timeout, slow_threshold_s=a.slow)
    if a.service == "nfs" and a.export:
        return NFSFileProbe(**common, export=a.export, uid=a.uid, gid=a.gid)
    if a.service == "nfs":
        return NFSProbe(**common, version=a.nfs_version)
    if a.service == "dns":
        return DNSProbe(**common, name=a.name)
    if a.service == "s3":
        return HTTPProbe(**common, path=a.path, tls=a.tls, insecure=a.insecure)
    return TCPProbe(**common)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch", help="monitor one service")
    w.add_argument("service", choices=PORTS)
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int)
    w.add_argument("--interval", type=float, default=5, help="seconds between checks")
    w.add_argument("--timeout", type=float, default=2, help="no reply after this = timeout")
    w.add_argument("--slow", type=float, default=0.5, help="replies slower than this are slow")
    pid = w.add_mutually_exclusive_group()
    pid.add_argument("--pid", type=int, help="local PID, for OS-level evidence (Linux)")
    pid.add_argument("--pidfile")
    w.add_argument("--webhook", help="URL that accepts a JSON {text: ...} POST")
    w.add_argument("--log", default="incidents.jsonl")
    w.add_argument("--export", help="NFSv4 path to check with a real lookup")
    w.add_argument("--uid", type=int, default=0, help="uid for the lookup")
    w.add_argument("--gid", type=int, default=0, help="gid for the lookup")
    w.add_argument("--nfs-version", type=int, default=4, help="for NULL, without --export")
    w.add_argument("--name", default="localhost", help="DNS name to query")
    w.add_argument("--path", default="/", help="HTTP path for s3")
    w.add_argument("--tls", action="store_true")
    w.add_argument("--insecure", action="store_true", help="skip TLS verification")
    f = sub.add_parser("feedback", help="record what an incident really was")
    f.add_argument("incident")
    f.add_argument("state", choices=[s.value for s in HiddenState])
    f.add_argument("--note", default="")
    f.add_argument("--log", default="incidents.jsonl")
    a = p.parse_args()

    if a.cmd == "feedback":
        path = Path(a.log)
        known = path.exists() and any(
            json.loads(line)["incident"] == a.incident for line in path.open())
        if not known:
            print(f"no incident {a.incident} in {path}", file=sys.stderr)
            return 1
        append(path, {"incident": a.incident, "t": time.time(), "event": "feedback",
                      "true_state": a.state, "note": a.note})
        return 0

    if a.service == "tcp" and not a.port:
        p.error("tcp needs --port")
    if a.service == "tcp":
        log("warning: a tcp check cannot detect a hung process")
    if a.service == "nfs" and not a.export:
        log("warning: without --export, a stuck filesystem behind NFS goes unseen")
    os_check = OSCheck(a.pid, a.pidfile) if a.pid or a.pidfile else None
    probe = build_probe(a)
    mon = Monitor(f"{a.service}://{a.host}:{probe.port}", probe, os_check,
                  a.webhook, a.log)
    try:
        while True:
            mon.step()
            time.sleep(a.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
