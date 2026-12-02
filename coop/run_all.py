# -*- coding: utf-8 -*-
"""
run_all.py -- runs EVERY coordination experiment of the benchmark in one go.

Part A  single-channel sweeps      noise / delay / velbias / phantom / miss, 5 levels,
                                  3/5/8 tasks, N seeds, blind group          (+ shared d=0 baseline)
Part B  combined degradation       d in {20,40,60,80} x loss {0,10,20,30}% x 3/5/8 tasks
                                  x {blind, aware} x N seeds                    (+ loss-only baselines)
Part B2 combined + robot failure   d in {0..80} x {blind, aware}, 5 tasks, fault at T/3, N seeds
Part C  scale-up                   50 robots (20 UAV + 30 UGV), d in {0,40,80}, 8 tasks, N_c seeds

Every episode is resumable: finished rows are read back from results/raw.csv and skipped,
so the run can be stopped and restarted at any time. After all jobs finish, analyze.py is
called automatically.

Usage:
  python run_all.py                 # everything, default seeds (30 / 20)
  python run_all.py --workers 8
  python run_all.py --parts A,B     # subset
  python run_all.py --quick         # 2 seeds per condition (smoke test)
"""
import argparse, csv, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import sim

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw.csv")

FIELDS = ["part", "channel", "level", "value", "degree", "n_tasks", "seed", "group", "loss", "fault",
          "n_uav", "n_ugv", "completion", "u_score", "makespan", "energy", "switches", "msgs",
          "min_dist", "collision", "mttr", "phi_gap", "regret_mean", "regret_max", "phantoms"]
KEYF = ["part", "channel", "level", "degree", "n_tasks", "seed", "group", "loss", "fault", "n_uav", "n_ugv"]

TASKS = (3, 5, 8)
LOSSES = (0.0, 0.10, 0.20, 0.30)
DEGREES = sim.DEG_LIST


def job(part, channel, level, value, degree, n_tasks, seed, group, loss, fault=False, n_uav=4, n_ugv=6):
    return dict(part=part, channel=channel, level=level, value=float(value), degree=degree, n_tasks=n_tasks,
                seed=seed, group=group, loss=float(loss), fault=bool(fault), n_uav=n_uav, n_ugv=n_ugv)


def build_jobs(seeds, seeds_c, parts):
    J = []
    if "A" in parts:
        for nt in TASKS:
            for s in range(seeds):
                J.append(job("A", "none", 0, 0.0, 0, nt, s, "blind", 0.0))
        for ch, (name, levels) in sim.SINGLE.items():
            for li in range(1, len(levels)):
                for nt in TASKS:
                    for s in range(seeds):
                        J.append(job("A", ch, li, levels[li], 100.0 * li / (len(levels) - 1), nt, s, "blind", 0.0))
    if "B" in parts:
        for d in DEGREES:
            for loss in LOSSES:
                for nt in TASKS:
                    for g in ("blind", "aware"):
                        for s in range(seeds):
                            J.append(job("B", "combined", d // 10, d, d, nt, s, g, loss))
        for loss in LOSSES[1:]:
            for nt in TASKS:
                for s in range(seeds):
                    J.append(job("B", "none", 0, 0.0, 0, nt, s, "blind", loss))
    if "B2" in parts:
        for d in (0,) + DEGREES:
            for g in ("blind", "aware"):
                for s in range(seeds):
                    J.append(job("B2", "none" if d == 0 else "combined", d // 10, d, d, 5, s, g, 0.0, fault=True))
                    J[-1]["fault_mode"] = "first_done"          # fault when the first task completes, so every episode is mid-mission
    if "C" in parts:
        for d in (0, 40, 80):
            for g in ("blind", "aware"):
                for s in range(seeds_c):
                    J.append(job("C", "none" if d == 0 else "combined", d // 10, d, d, 8, s, g, 0.0,
                                  n_uav=20, n_ugv=30))
    return J


def worker(kw):
    ch = kw["channel"]
    cfg = sim.blank_cfg() if ch == "none" else (sim.cfg_from_channel(ch, kw["level"]) if ch in sim.SINGLE
                                                else sim.cfg_from_degree(kw["degree"]))
    r = sim.run_episode(kw["n_tasks"], kw["seed"], cfg, group=kw["group"], loss=kw["loss"], fault=kw["fault"],
                        n_uav=kw["n_uav"], n_ugv=kw["n_ugv"], degree=kw["degree"],
                        fault_mode=kw.get("fault_mode", "fixed"))
    out = dict(kw); out.update(r)
    return {k: out.get(k) for k in FIELDS}


def key_of(row):
    return tuple(row[k] for k in KEYF)


def done_keys():
    done = set()
    if os.path.exists(RAW):
        with open(RAW, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["part"], r["channel"], int(float(r["level"])), int(float(r["degree"])), int(float(r["n_tasks"])),
                          int(float(r["seed"])), r["group"], float(r["loss"]), r["fault"] == "True",
                          int(float(r["n_uav"])), int(float(r["n_ugv"]))))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="A,B,B2,C")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seeds-c", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-analyze", action="store_true")
    a = ap.parse_args()
    parts = [p.strip().upper() for p in a.parts.split(",") if p.strip()]
    seeds, seeds_c = (2, 2) if a.quick else (a.seeds, a.seeds_c)

    os.makedirs(RES, exist_ok=True)
    used_map = "default"
    cal = os.path.join(ROOT, "perception", "calibration_map.json")
    if os.path.exists(cal):
        with open(cal, encoding="utf-8") as f:
            cj = json.load(f)
        if "map" in cj:
            cm = cj["map"].get("combined")
            if cm:
                sim.set_combined_map(cm); used_map = "perception/calibration_map.json"
                print("combined map loaded:", {d: (round(v["q_miss"], 3), round(v["lam_ph"], 3)) for d, v in sim.COMBINED.items()})

    jobs = build_jobs(seeds, seeds_c, parts)
    done = done_keys()
    jobs = [j for j in jobs if key_of(j) not in done]
    print("parts=%s  seeds=%d  seeds_c=%d  workers=%d" % (",".join(parts), seeds, seeds_c, a.workers))
    print("combined map:", used_map)
    print("jobs to run: %d  (already done: %d)" % (len(jobs), len(done)), flush=True)
    t0 = time.time()
    if jobs:
        write_header = not os.path.exists(RAW)
        with open(RAW, "a", newline="", encoding="utf-8") as f:
            if write_header:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            n = 0
            if a.workers > 1:
                from multiprocessing import Pool
                with Pool(a.workers) as pool:
                    for row in pool.imap_unordered(worker, jobs, chunksize=4):
                        f_out = csv.DictWriter(f, fieldnames=FIELDS); f_out.writerow(row)
                        n += 1
                        if n % 100 == 0 or n == len(jobs):
                            f.flush()
                            el = time.time() - t0
                            print("  %d/%d  %.0fs elapsed  ETA %.0fs" % (n, len(jobs), el, el / n * (len(jobs) - n)), flush=True)
            else:
                for kw in jobs:
                    f_out = csv.DictWriter(f, fieldnames=FIELDS); f_out.writerow(worker(kw))
                    n += 1
                    if n % 100 == 0 or n == len(jobs):
                        f.flush()
                        el = time.time() - t0
                        print("  %d/%d  %.0fs elapsed  ETA %.0fs" % (n, len(jobs), el, el / n * (len(jobs) - n)), flush=True)
        print("all jobs finished in %.0f s" % (time.time() - t0), flush=True)
    else:
        print("nothing to run: all jobs already finished", flush=True)
    with open(os.path.join(RES, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(parts=parts, seeds=seeds, seeds_c=seeds_c, combined_map=used_map,
                       combined=sim.COMBINED, single={k: v[1] for k, v in sim.SINGLE.items()},
                       aware_policy={d: sim.aware_policy(d / 100.0) for d in DEGREES},
                       q_det=sim.Q_DET, phantom_life=sim.PHANTOM_LIFE), f, indent=2)
    if not a.no_analyze:
        import analyze
        analyze.main()


if __name__ == "__main__":
    main()
