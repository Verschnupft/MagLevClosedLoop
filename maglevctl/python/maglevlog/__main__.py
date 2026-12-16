import argparse
from datetime import datetime

import numpy as np

from maglevlog import STATES, load, to_csv

p = argparse.ArgumentParser(prog="maglevlog", description="Summary of a cycle log; with --csv also as a table.")
p.add_argument("file")
p.add_argument("--csv", help="write the cycles to this new file")
p.add_argument("--every", type=int, default=1, help="only every N-th cycle in the CSV")
a = p.parse_args()

h, r = load(a.file)
print(f"{h['config']}\nstart {datetime.fromtimestamp(h['start_unix_ns'] * 1e-9):%Y-%m-%d %H:%M:%S}, {len(r)} cycles, "
      f"{len(r) * 0.00025:.1f} s, {h['record_bytes']} bytes per cycle")
print("active: " + ", ".join(f"{k} {v.rsplit('/', 1)[-1]}" for k, v in h["active"].items() if v))
print(f"program: {h['program'].rsplit('/', 1)[-1] or 'none'}")
if len(r):
    print(f"dropped records: {int(r['cycle'][-1]) + 1 - len(r)}")
    print(f"{'us':<10}{'mean':>8}{'p99':>8}{'max':>8}{'> 250':>8}")
    rows = [(n, np.asarray(r[n])) for n in ("cycle_us", "comp_us", "est_us", "ctrl_us")]
    if len(r) > 1:
        step = np.diff(np.asarray(r["cycle"]).astype(np.int64))
        rows.append(("period", np.diff(np.asarray(r["t_ns"]))[step == 1] * 1e-3))
    for n, v in rows:
        if len(v):
            over = int((v > 250).sum()) if n != "period" else "-"
            print(f"{n:<10}{v.mean():8.1f}{np.percentile(v, 99):8.1f}{v.max():8.1f}{over:>8}")
    print(f"first cycle: {r['cycle_us'][0]:.1f} us")
    s = np.asarray(r["state"])
    cut = np.flatnonzero(np.diff(s)) + 1
    for i, k in zip(np.r_[0, cut][:40], np.r_[cut, len(s)][:40]):
        print(f"  {i * 0.00025:8.3f} s  {STATES[s[i]]:<9} {(k - i) * 0.00025:8.3f} s")
if a.csv:
    to_csv(r, a.csv, a.every)
    print(f"wrote {a.csv}")
