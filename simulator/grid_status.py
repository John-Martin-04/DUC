"""Progress of the simulator grid (sim_rq2_grid.sh): done, running, waiting, failed, and finish estimates.

Read-only: looks at results/sim/logs/<PREFIX>_*.log and the sim.py processes now running; changes nothing.
It prints rounds and timings only, never scores, so it is safe to use during the RQ2 main runs on test.
Run from DUC/simulator:
  python grid_status.py                    # validation pilot (sim_grid_*)
  PREFIX=rq2_sim python grid_status.py     # RQ2 main runs on test (rq2_sim_*)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROUNDS = 120
PREFIX = os.environ.get("PREFIX", "sim_grid")
SPLITS = ["household", "iid", "dir1", "dir0.1", "unequal"]
KS = [28, 20, 10, 5]
LOGS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "sim" / "logs"
ROUND = re.compile(r": round (\d+)/(\d+) done \((\d+) s\)")
FINISHED = re.compile(r": finished in ([\d.]+) min")


def queue() -> list[tuple[int, str]]:   # (K, name) in the grid's own order
    return [(k, f"{PREFIX}_{s}_k{k}_s{seed}") for k in KS for seed in range(5) for s in SPLITS]


def running_names() -> set[str]:
    out = subprocess.run(["pgrep", "-af", "sim.py"], capture_output=True, text=True).stdout
    grid = {name for _, name in queue()}
    return set(re.findall(r"--name (\S+)", out)) & grid


def state(name: str, live: set[str]) -> tuple[str, int, int | None]:
    """(status, last round, seconds per round) from the run's log."""
    log = LOGS / f"{name}.log"
    if not log.exists():
        return ("running", 0, None) if name in live else ("waiting", 0, None)
    lines = log.read_text(errors="replace").splitlines()
    if any(FINISHED.search(x) for x in lines[-3:]):
        return "done", ROUNDS, None
    rounds = [m for m in (ROUND.search(x) for x in lines) if m]
    last = int(rounds[-1].group(1)) if rounds else 0
    secs = int(rounds[-1].group(3)) if rounds else None
    if name in live:
        return "running", last, secs
    return "failed" if any("Error" in x or "Traceback" in x for x in lines) else "stopped", last, secs


def left_minutes(rows, per_round: float, jobs: int) -> float:
    """Rough wall-clock minutes for these runs: remaining rounds shared over the parallel slots."""
    run = [(ROUNDS - r) * per_round for st, r, _ in rows if st == "running"]
    wait = [ROUNDS * per_round + 60 for st, _, _ in rows if st in ("waiting", "stopped", "failed")]   # these start again from round 1
    if not run and not wait:
        return 0.0
    if not wait:
        return max(run) / 60
    return max(max(run, default=0), (sum(run) + sum(wait)) / max(jobs, 1)) / 60


def main() -> None:
    live = running_names()
    q = queue()
    st = {name: state(name, live) for _, name in q}
    count = {s: sum(1 for v in st.values() if v[0] == s) for s in ("done", "running", "waiting", "stopped", "failed")}
    print(f"Grid {PREFIX}: {count['done']} done, {count['running']} running, {count['waiting']} waiting"
          + (f", {count['stopped']} stopped" if count["stopped"] else "")
          + (f", {count['failed']} FAILED" if count["failed"] else "") + f" (of {len(q)})")
    now_running = [(n, v) for n, v in st.items() if v[0] == "running"]
    for n, (_, r, s) in now_running:
        print(f"  {n:<28} round {r:>3}/{ROUNDS}" + (f"   {s} s/round" if s else "   starting"))
    for n, v in st.items():
        if v[0] in ("failed", "stopped"):
            print(f"  {n:<28} {v[0]} at round {v[1]}: see {LOGS / (n + '.log')}")
    if not live:
        if count["done"] == len(q):
            print("\nGrid complete: all runs finished.")
            return
        env = "" if PREFIX == "sim_grid" else f"PREFIX={PREFIX} "
        console = "sim_grid_console.txt" if PREFIX == "sim_grid" else f"{PREFIX}_console.txt"
        print("\nNo sim.py is running. To continue (finished runs are skipped):\n"
              f"  cd /mnt/d/Code/SU/PROJECTS/DUC && source .venv/bin/activate && {env}JOBS=5 bash sim_rq2_grid.sh 2>&1 | tee -a results/{console}")
        return
    speeds = [s for _, (_, _, s) in now_running if s]
    per_round = sum(speeds) / len(speeds) if speeds else 18.0
    jobs = max(len(live), 1)
    now = datetime.now()
    print()
    for k in KS:
        rows = [st[n] for kk, n in q if kk == k]
        done = sum(1 for v in rows if v[0] == "done")
        if done == len(rows):
            print(f"{k:>2} clients: {done}/{len(rows)} done")
            continue
        others = [st[n] for kk, n in q if kk in KS[:KS.index(k)]]   # columns that run before this one
        m = left_minutes(others + rows, per_round, jobs)
        print(f"{k:>2} clients: {done}/{len(rows)} done, about {int(m // 60)} h {int(m % 60):02d} min left "
              f"({(now + timedelta(minutes=m)):%a %H:%M})")
    m = left_minutes(list(st.values()), per_round, jobs)
    print(f"Whole grid: about {int(m // 60)} h {int(m % 60):02d} min left ({(now + timedelta(minutes=m)):%a %H:%M}); "
          f"{jobs} at once, {per_round:.0f} s per round. Household runs with fewer homes are faster, so this runs long.")


if __name__ == "__main__":
    main()
