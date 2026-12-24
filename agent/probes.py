"""Probes turn a real (or simulated) process into an Observation.

A probe sends a real request and waits for the reply. A bare TCP connect is
not enough: the kernel completes the handshake from the listen backlog even
when the process is stopped or deadlocked, so a hung service looks healthy.
TCPProbe is kept only for services with no protocol probe yet.
"""

from __future__ import annotations

import os
import random
import socket
import ssl
import struct
import time
from dataclasses import dataclass

from .belief import Observation


@dataclass
class ProbeResult:
    observation: Observation
    latency_ms: float | None


class BadResponse(Exception):
    """The service answered, but with an error or something unparseable."""


class Probe:
    """Runs exchange() under one overall deadline and classifies the outcome."""

    def __init__(self, host: str, port: int, timeout_s: float = 2.0,
                 slow_threshold_s: float = 0.5):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.slow_threshold_s = slow_threshold_s
        self._deadline = 0.0

    def exchange(self) -> None:
        raise NotImplementedError

    def probe(self) -> ProbeResult:
        try:  # resolve first: a resolver failure is not the target's fault
            socket.getaddrinfo(self.host, self.port)
        except OSError:
            return ProbeResult(Observation.INCONCLUSIVE, None)
        start = time.monotonic()
        self._deadline = start + self.timeout_s
        try:
            self.exchange()
            obs = (Observation.SUCCESS_SLOW
                   if time.monotonic() - start > self.slow_threshold_s
                   else Observation.SUCCESS_FAST)
        except TimeoutError:
            obs = Observation.TIMEOUT
        except ConnectionRefusedError:
            obs = Observation.ERROR_REFUSED
        except (BadResponse, ConnectionError, ssl.SSLError):
            obs = Observation.ERROR_RESPONSE
        except OSError:  # no route, network down, out of descriptors, ...
            obs = Observation.INCONCLUSIVE
        return ProbeResult(obs, round((time.monotonic() - start) * 1000, 1))

    def _left(self) -> float:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    def _connect(self) -> socket.socket:
        return socket.create_connection((self.host, self.port), timeout=self._left())

    def _recv(self, sock: socket.socket, n: int) -> bytes:
        sock.settimeout(self._left())
        data = sock.recv(n)
        if not data:
            raise BadResponse("connection closed without a full reply")
        return data

    def _recv_exact(self, sock: socket.socket, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            buf += self._recv(sock, n - len(buf))
        return buf


class TCPProbe(Probe):
    """Port check only. CANNOT detect a hung process (see module docstring)."""

    def exchange(self) -> None:
        self._connect().close()


class NFSProbe(Probe):
    """ONC RPC NULL call (RFC 5531) to the NFS program, v4 by default."""

    def __init__(self, *args, version: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.version = version

    def exchange(self) -> None:
        xid = random.getrandbits(32)
        # xid, CALL, rpcvers 2, NFS program, version, proc NULL, no cred, no verf
        call = struct.pack(">10I", xid, 0, 2, 100003, self.version, 0, 0, 0, 0, 0)
        with self._connect() as sock:
            sock.sendall(struct.pack(">I", 0x80000000 | len(call)) + call)
            size = struct.unpack(">I", self._recv_exact(sock, 4))[0] & 0x7FFFFFFF
            if not 24 <= size <= 4096:
                raise BadResponse("not an RPC reply")
            r = struct.unpack(">6I", self._recv_exact(sock, size)[:24])
        if r[0] != xid or r[1] != 1 or r[2] != 0 or r[5] != 0:
            raise BadResponse(f"RPC error: {r}")


class DNSProbe(Probe):
    """One UDP query. NXDOMAIN counts as an answer; SERVFAIL does not."""

    def __init__(self, *args, name: str = "localhost", **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name

    def exchange(self) -> None:
        qid = random.getrandbits(16)
        qname = b"".join(bytes([len(p)]) + p
                         for p in self.name.encode("idna").strip(b".").split(b"."))
        query = struct.pack(">6H", qid, 0x0100, 1, 0, 0, 0) + qname + b"\0\0\1\0\1"
        family = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_DGRAM)[0][0]
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            sock.connect((self.host, self.port))
            sock.send(query)
            while True:
                reply = self._recv(sock, 4096)
                if len(reply) >= 12 and reply[:2] == query[:2]:
                    break  # anything else is a stray packet
        if not reply[2] & 0x80 or reply[3] & 0x0F not in (0, 3):
            raise BadResponse(f"DNS rcode {reply[3] & 0x0F}")


class HTTPProbe(Probe):
    """GET for S3 endpoints. 4xx is fine (S3 denies anonymous calls); 5xx is not."""

    def __init__(self, *args, path: str = "/", tls: bool = False,
                 insecure: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = path
        self.context = None
        if tls:
            self.context = ssl.create_default_context()
            if insecure:
                self.context.check_hostname = False
                self.context.verify_mode = ssl.CERT_NONE

    def exchange(self) -> None:
        sock = self._connect()
        try:
            if self.context:
                sock.settimeout(self._left())
                sock = self.context.wrap_socket(sock, server_hostname=self.host)
            sock.sendall(f"GET {self.path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\n"
                         "Connection: close\r\n\r\n".encode())
            line = b""
            while b"\r\n" not in line and len(line) < 4096:
                line += self._recv(sock, 1024)
        finally:
            sock.close()
        parts = line.split(b"\r\n")[0].split()
        if len(parts) < 2 or not parts[0].startswith(b"HTTP/") or not parts[1].isdigit():
            raise BadResponse("not an HTTP reply")
        if int(parts[1]) >= 500:
            raise BadResponse(f"HTTP {int(parts[1])}")


class OSCheck:
    """Reads process state from /proc. Linux, same host only."""

    def __init__(self, pid: int | None = None, pidfile: str | None = None):
        self.pid = pid
        self.pidfile = pidfile

    def check(self) -> Observation:
        try:  # re-read each time: the PID changes across restarts
            pid = int(open(self.pidfile).read()) if self.pidfile else self.pid
        except FileNotFoundError:
            return Observation.OS_PROC_DEAD
        except (OSError, ValueError):
            return Observation.INCONCLUSIVE
        if not os.path.isdir("/proc/self"):
            return Observation.INCONCLUSIVE
        try:
            with open(f"/proc/{pid}/stat") as f:
                state = f.read().rpartition(")")[2].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return Observation.OS_PROC_DEAD
        except OSError:
            return Observation.INCONCLUSIVE
        if state in "ZXx":
            return Observation.OS_PROC_DEAD
        if state in "DTt":
            return Observation.OS_PROC_BLOCKED
        return Observation.OS_PROC_ALIVE


class SimulatedProbe:
    """Scriptable fake process for demos/tests.

    mode controls the behavior pattern:
      "healthy" - always fast success
      "degraded" - always slow success
      "hung" - always timeout
      "failed" - always connection refused
      "flaky_then_hang" - starts healthy, transitions to hung after
                           `switch_after` calls (models a real onset)
    """

    def __init__(self, mode: str = "healthy", switch_after: int = 5):
        self.mode = mode
        self.switch_after = switch_after
        self._calls = 0

    def probe(self) -> ProbeResult:
        self._calls += 1
        effective_mode = self.mode
        if self.mode == "flaky_then_hang" and self._calls > self.switch_after:
            effective_mode = "hung"
        elif self.mode == "flaky_then_hang":
            effective_mode = "healthy"

        if effective_mode == "healthy":
            return ProbeResult(Observation.SUCCESS_FAST, random.uniform(5, 40))
        if effective_mode == "degraded":
            return ProbeResult(Observation.SUCCESS_SLOW, random.uniform(600, 1500))
        if effective_mode == "hung":
            return ProbeResult(Observation.TIMEOUT, None)
        if effective_mode == "failed":
            return ProbeResult(Observation.ERROR_REFUSED, None)
        raise ValueError(f"unknown mode: {effective_mode}")


class SimulatedOSCheck:
    """Scriptable fake OS-level PID check, paired with SimulatedProbe."""

    def __init__(self, alive: bool = True):
        self.alive = alive

    def check(self) -> Observation:
        return Observation.OS_PROC_ALIVE if self.alive else Observation.OS_PROC_DEAD
