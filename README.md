# ai-dfs-proc-monitor

Watches a storage or infrastructure service and decides whether it is
**Healthy, Degraded, Hung or Failed**, then tells a human when it matters.
Works with NFS Ganesha, DNS and S3 endpoints. Python 3.10+,
no dependencies.

## Use it

```bash
python3 monitor.py watch nfs --host 10.0.0.5 --export /data
python3 monitor.py watch nfs --export /data --pidfile /var/run/ganesha/ganesha.pid   # same host: adds OS evidence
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

## The NFS check

`--export` takes the NFSv4 path clients mount. The probe looks up a random,
non-existent name there, so the server has to ask its filesystem. "No such
file" is the healthy answer. Nothing is written. Without `--export` it only
sends NFS NULL, which keeps succeeding while the filesystem is stuck.

A stuck lookup holds a server thread, so the probe keeps at most one
outstanding and waits on it instead of sending more. When it alerts, it also
sends NULL and says whether the whole server is stuck or only what is behind it.

## How it decides

1. **Probe.** Send a real request: an NFS lookup, a DNS query, or an HTTP GET.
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
- **The NFS lookup covers one export, metadata only.** It does not read or write
  file data, and the operating system may answer it from its own cache.
- **The NFS lookup needs NFSv4.0 and `sec=sys`.** Kerberos-only, 4.1-only or
  v3-only servers are not supported yet. If access is refused, it reports blind.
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
