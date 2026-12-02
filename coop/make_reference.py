# -*- coding: utf-8 -*-
"""
make_reference.py -- one-off helper. Extracts the LP-PFG S1 rows of the original
lp-pfg/simulation/results_v2.csv into reference/lppfg_s1_reference.csv, which
regression_test.py uses as an external anchor.

Usage: python make_reference.py "<path to lp-pfg/simulation/results_v2.csv>"
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1]
dst = os.path.join(HERE, "..", "reference", "lppfg_s1_reference.csv")
os.makedirs(os.path.dirname(dst), exist_ok=True)
cols = ["n_tasks", "seed", "completion", "u_score", "makespan", "energy", "switches", "msgs", "min_dist", "collision"]
n = 0
with open(src, encoding="utf-8") as f, open(dst, "w", newline="", encoding="utf-8") as g:
    w = csv.DictWriter(g, fieldnames=cols)
    w.writeheader()
    for r in csv.DictReader(f):
        if r["method"] == "LPPFG" and r["scenario"] == "S1":
            w.writerow({k: r[k] for k in cols})
            n += 1
print("wrote %d rows -> %s" % (n, dst))
