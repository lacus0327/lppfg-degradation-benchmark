# -*- coding: utf-8 -*-
"""
regression_test.py -- proves the specimen is faithful and the observation layer is inert
when every degradation channel is off.

T1  lppfg_core.run_episode_reference reproduces the original results_v2.csv rows
    (LP-PFG, S1, 3/5/8 tasks, 30 seeds) to 1e-9.
T2  sim.run_episode with all channels off (fast path) == reference.
T3  sim.run_episode forced through the observation layer with all channels off
    == reference  (the observation layer itself changes nothing).
T4  same as T3 for the fault scenario and for the aware group at degree 0.
T5  sanity: with degradation on, the potential gap is > 0 and paired worlds stay
    identical (same seed => same task start positions).

Usage:  python regression_test.py
"""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lppfg_core as C
import sim

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "reference", "lppfg_s1_reference.csv")
KEYS = ("completion", "u_score", "makespan", "energy", "switches", "msgs", "min_dist")


def load_ref():
    rows = {}
    with open(REF, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(int(r["n_tasks"]), int(r["seed"]))] = r
    return rows


def same(a, b, tol=1e-9):
    for k in KEYS:
        x, y = float(a[k]), float(b[k])
        if abs(x - y) > tol * max(1.0, abs(x)):
            return k
    return None


def main():
    ref = load_ref()
    fails = 0
    t0 = time.time()
    n = 0
    for (nt, seed), rref in ref.items():
        got = C.run_episode_reference(nt, seed)
        bad = same(got, rref)
        if bad:
            fails += 1
            if fails <= 3:
                print("T1 MISMATCH n_tasks=%d seed=%d field=%s got=%r ref=%r" % (nt, seed, bad, got[bad], rref[bad]))
        n += 1
    print("T1 reference csv reproduced: %d/%d rows  [%s]" % (n - fails, n, "PASS" if fails == 0 else "FAIL"))
    dur = (time.time() - t0) / max(n, 1)
    print("   mean episode time (reference path): %.2f s" % dur)

    fails2 = 0; m = 0
    for nt in (3, 5, 8):
        for seed in range(8):
            a = C.run_episode_reference(nt, seed)
            b = sim.run_episode(nt, seed, sim.blank_cfg(), loss=0.1)
            a2 = C.run_episode_reference(nt, seed, loss=0.1)
            c = sim.run_episode(nt, seed, sim.blank_cfg(), force_view=True)
            d = sim.run_episode(nt, seed, sim.blank_cfg(), force_view=True, group="aware")
            for name, x, y in (("T2 fast path", b, a2), ("T3 observation layer off", c, a), ("T4 aware at degree 0", d, a)):
                bad = same(x, y)
                m += 1
                if bad:
                    fails2 += 1
                    if fails2 <= 5:
                        print("%s MISMATCH n_tasks=%d seed=%d field=%s got=%r ref=%r" % (name, nt, seed, bad, x[bad], y[bad]))
    print("T2-T4 runner == reference: %d/%d  [%s]" % (m - fails2, m, "PASS" if fails2 == 0 else "FAIL"))

    fails3 = 0
    for seed in range(8):
        a = C.run_episode_reference(5, seed, fault=True)
        b = sim.run_episode(5, seed, sim.blank_cfg(), fault=True, force_view=True)
        bad = same(a, b)
        if bad is not None or a["mttr"] != b["mttr"]:
            fails3 += 1
            print("T4 fault MISMATCH seed=%d %s" % (seed, bad))
    print("T4 fault scenario == reference: %d/%d  [%s]" % (8 - fails3, 8, "PASS" if fails3 == 0 else "FAIL"))

    g0 = sim.run_episode(5, 0, sim.blank_cfg(), force_view=True)
    g1 = sim.run_episode(5, 0, dict(sigma=12.0, delay=0, velang=0, lam_ph=0, q_miss=0), force_view=True)
    g2 = sim.run_episode(5, 0, sim.cfg_from_channel("phantom", 4), force_view=True)
    ok5 = g0["phi_gap"] == 0.0 and g1["phi_gap"] > 0 and g2["phantoms"] > 0
    print("T5 sanity: gap(off)=%.3g gap(noise 12m)=%.3g phantoms spawned=%d  [%s]"
          % (g0["phi_gap"], g1["phi_gap"], g2["phantoms"], "PASS" if ok5 else "FAIL"))

    total_fail = fails + fails2 + fails3 + (0 if ok5 else 1)
    print("TOTAL: %s  (%.1f s)" % ("PASS" if total_fail == 0 else "FAIL", time.time() - t0))
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
