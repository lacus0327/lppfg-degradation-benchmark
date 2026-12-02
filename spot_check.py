# -*- coding: utf-8 -*-
"""Independent spot check: reads results/raw.csv directly, no analysis code involved.

Run from the repository root:  python spot_check.py
Expected values (30 paired seeds per condition, except Part C with 20):
  - check 1: 8 tasks, 30% packet loss, d = 80%, blind group: completion ~ 0.883
  - check 2: missed detection at the strongest level (q = 0.5):  completion = 1.0
  - check 3: false detection at the strongest level (0.2/s, 8 tasks): completion ~ 0.796
  - check 4: position error at the strongest level (24 m): 0.767 / 0.547 / 0.875
  - check 5: 50 robots at d = 0: 6 of 40 episodes with a collision
"""
import csv, os

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "raw.csv")
rows = list(csv.DictReader(open(RAW, encoding="utf-8")))
print("total episodes:", len(rows))


def pick(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def mean(xs, k="completion"):
    return sum(float(r[k]) for r in xs) / len(xs)


a = pick(part="B", n_tasks="8", loss="0.3", degree="80", group="blind")
a0 = pick(part="B", channel="none", n_tasks="8", loss="0.3")
print("check 1  8 tasks + 30% packet loss + d = 80% (blind):", len(a), "episodes, completion =", round(mean(a), 3),
      "| same-loss zero-degradation baseline:", round(mean(a0), 3))
print("         first 5 episodes (seed, completion, makespan s):", [(r["seed"], r["completion"], r["makespan"]) for r in a[:5]])
b = pick(part="A", channel="miss", level="4")
print("check 2  missed detection at strongest level (50% per-round loss):", len(b), "episodes, completion =", round(mean(b), 4))
c = pick(part="A", channel="phantom", level="4", n_tasks="8")
print("check 3  false detection at strongest level (0.2 false tasks/s, 8 tasks):", len(c), "episodes, completion =", round(mean(c), 3))
d0 = pick(part="A", channel="none", n_tasks="8")
print("         reference: zero degradation, 8 tasks:", round(mean(d0), 3))
n = pick(part="A", channel="noise", level="4")
print("check 4  position error at strongest level (24 m):", [(nt, round(mean([r for r in n if r["n_tasks"] == nt]), 3)) for nt in ("3", "5", "8")])
e = pick(part="C", degree="0")
print("check 5  50 robots, d = 0, episodes with a collision:", sum(1 for r in e if r["collision"] == "True"), "/", len(e))
