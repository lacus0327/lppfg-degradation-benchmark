# -*- coding: utf-8 -*-
"""
diagnose_fault.py -- explains why some fault episodes record coverage restoration
and others do not. Replays Part B2 (combined degradation, fault at T/3) with the
diagnostic coverage log and reports, per seed: which unfinished tasks lacked an
assigned interceptor after the fault, for how many decision rounds, and whether
they eventually completed.

Usage: python diagnose_fault.py [degree]   (default 0)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim

DEG = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cfg = sim.blank_cfg() if DEG == 0 else sim.cfg_from_degree(DEG)
rows = []
for seed in range(30):
    r = sim.run_episode(5, seed, cfg, group="blind", fault=True, degree=float(DEG))
    cov = r["fault_cov"]
    recorded = r["mttr"] is not None
    if not cov:
        print("seed %-2d NOT recorded | completion %.3f | makespan %.0f | episode ended (step %d) "
              "BEFORE the first decision round after the fault -- criterion never evaluated" % (
                  r["seed"], r["completion"], r["makespan"], int(round(r["makespan"] / 0.5))))
        continue
    fault_step = cov[0][0] - 5  # first recorded round is fault_step + one decision period
    gap_rounds = [(s, n, m) for s, n, m in cov if m]
    first_clean = next((s for s, n, m in cov if not m and s > fault_step), None)
    rows.append(dict(seed=seed, recorded=recorded, mttr=r["mttr"],
                     completion=r["completion"], makespan=r["makespan"],
                     n_gap=len(gap_rounds), gap=gap_rounds, first_clean=first_clean))

n_rec = sum(1 for r in rows if r["recorded"])
print()
print("degree d = %d%%, seeds = 30, restoration recorded in %d/30" % (DEG, n_rec))
print()
for r in rows:
    if r["recorded"]:
        continue
    first = r["gap"][0]; last = r["gap"][-1]
    print("seed %-2d NOT recorded | completion %.3f | makespan %.0f | gap rounds: %d "
          "| first gap at step %d (unfinished=%d, missing=%s) | last gap at step %d (unfinished=%d, missing=%s)" % (
              r["seed"], r["completion"], r["makespan"], r["n_gap"],
              first[0], first[1], first[2], last[0], last[1], last[2]))
print()
for r in rows:
    if not r["recorded"] and r["n_gap"]:
        # per-task persistence of the missing-interceptor condition
        per = {}
        for s, n, m in r["gap"]:
            for t in m:
                per.setdefault(t, []).append(s)
        print("seed %-2d missing-task persistence:" % r["seed"], {t: "%d rounds, steps %d-%d" % (len(v), v[0], v[-1]) for t, v in per.items()})
