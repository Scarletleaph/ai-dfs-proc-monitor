# ai-dfs-proc-monitor

Watches a storage or infrastructure service and decides whether it is
**Healthy, Degraded, Hung or Failed**, then tells a human when it matters.
Works with NFS (built for NFS-Ganesha), DNS and S3 endpoints. Python 3.10+,
no dependencies.

## Why not a port check?

A hung process still passes a port check, because the kernel accepts TCP
connections on its behalf. Against NFS-Ganesha 4.3 frozen with `SIGSTOP`:

| Check | Result |
|---|---|
| TCP connect to the NFS port | success in 0.1 ms |
| NFS NULL call (this tool) | timeout: the service is hung |

## Use it

```bash
python3 monitor.py watch nfs --host 10.0.0.5
python3 monitor.py watch nfs --pidfile /var/run/ganesha/ganesha.pid   # same host: adds OS evidence
python3 monitor.py watch dns --host 10.0.0.2 --name example.com
python3 monitor.py watch s3  --host s3.local --port 6001 --tls
```

Add `--webhook URL` to POST each notification as `{"text": "..."}`.
Tune `--interval`, `--timeout` and `--slow` per service.

Incidents go to `incidents.jsonl`. Record what an incident really was, to build
the labelled data needed for calibration:

```bash
python3 monitor.py feedback df2ee2f0 Hung --note "FSAL deadlock"
```

## How it decides

1. **Probe.** Send a real request: NFS NULL, a DNS query, or an HTTP GET.
2. **Update belief.** Bayes' rule over the four states. A 1% floor keeps a long
   healthy streak from hiding a new hang.
3. **Act.**
   - P(Healthy) > 0.9: wait.
   - P(Hung) + P(Failed) > 0.7: send to a human.
   - Otherwise gather evidence: read `/proc` state if a PID is given, and probe
     again. Still unsure after three rounds: send to a human.

One page per incident, a second only if it gets worse, and one on recovery. If
the probe itself cannot run three times in a row (no route, name resolution
failure), it reports that it is blind instead of guessing.

## Limits

- **The probabilities and thresholds are hand-picked**, not measured. Calibrate
  them on your own incidents before trusting them in production.
- **NFS NULL does no file I/O.** It can succeed while the backing filesystem is
  stuck.
- **A dropped packet path looks like a hang** from a remote host. Run it on the
  same host with `--pid` or `--pidfile` to tell them apart.
- **SMB and Active Directory have no protocol probe yet.** `watch tcp` covers
  the port only and cannot detect a hang.
- **It never restarts or fails over anything.** That needs fencing first.

## Develop

```bash
python3 -m unittest discover -s tests -b
python3 demo.py --mode flaky_then_hang     # simulated, no services needed
```

The end-to-end tests freeze real processes with `SIGSTOP`, so run them on Linux.

| File | Role |
|---|---|
| `monitor.py` | CLI, watch loop, incidents, notifications |
| `agent/probes.py` | protocol probes and `/proc` check |
| `agent/belief.py` | states, observations, belief update |
| `agent/policy.py` | belief to action |
| `agent/core.py` | one case: evidence history and summary |
| `agent/costs.py` | cost table for offline scoring |
