# -*- coding: utf-8 -*-
"""
sim.py -- observation layer + degraded episode runner.

Design rule: the LP-PFG decision rule (lppfg_core.step_lppfg) reads task positions,
task velocities and the robot's own position. Degradation alters ONLY what the
rule reads (task views, candidate set, self-localisation view). The best-response
rule, payoff, hysteresis and motion law are untouched.

With every channel at level 0 the runner reproduces lppfg_core.run_episode_reference
exactly (checked by regression_test.py).

Degradation channels (each a scalar parameter; 0 = off):
  sigma   [m]    Gaussian error on observed task position and own position
  delay   [s]    observation latency: views are the world state `delay` seconds ago
  velang  [deg]  systematic error in estimated task heading (intercept-point bias)
  lam_ph  [1/s]  phantom arrival rate: false-positive task regions that attract robots
  q_miss  [-]    per-round probability of losing a currently detected task
                 (re-detection probability per round q_det = 0.5 when any miss is on)

Groups:
  blind -- layered default: no awareness of degradation
  aware -- tabulated oracle reference (NOT a contribution of the paper): tasks must be
           seen `confirm` consecutive rounds before entering the candidate set, a
           just-lost task stays in the candidate set for `persist` rounds, and the
           switching margin EPS_H is scaled. Parameters are looked up from the true
           degradation degree. At degree 0, aware == blind.
"""
import math
import numpy as np
import lppfg_core as C

Q_DET = 0.5                     # re-detection probability per decision round when miss is on
PHANTOM_LIFE = 15.0             # phantom regions live 15 s (6 decision rounds)

# ---------------------------------------------------------------- configs
# Single-channel sweeps (Part A). Level 0 is shared by all channels.
SINGLE = {
    "noise":   ("sigma",  [0.0, 2.4, 6.0, 12.0, 24.0]),
    "delay":   ("delay",  [0.0, 10.0, 25.0, 50.0, 100.0]),
    "velbias": ("velang", [0.0, 45.0, 90.0, 135.0, 180.0]),
    "phantom": ("lam_ph", [0.0, 0.02, 0.05, 0.10, 0.20]),
    "miss":    ("q_miss", [0.0, 0.05, 0.15, 0.30, 0.50]),
}

def blank_cfg():
    return dict(sigma=0.0, delay=0.0, velang=0.0, lam_ph=0.0, q_miss=0.0)

def cfg_from_channel(channel, level):
    """Single-channel configuration: one channel at its `level`, all others off."""
    cfg = blank_cfg()
    if channel == "none" or level == 0:
        return cfg
    key, levels = SINGLE[channel]
    cfg[key] = float(levels[level])
    return cfg

DEG_LIST = (10, 20, 30, 40, 50, 60, 70, 80)   # combined degrees, 10% resolution


def combined_levels():
    """Combined degradation degree d (%). Values per channel are linear in f = d/100.
    Defaults are used unless perception/calibration_map.json supplies measured
    miss / false-alarm rates (loaded by run_all.py -> set_combined_map)."""
    out = {}
    for d in DEG_LIST:
        f = d / 100.0
        out[d] = dict(sigma=12.0 * f, delay=25.0 * f, velang=90.0 * f,
                      lam_ph=0.10 * f, q_miss=0.30 * f)
    return out

COMBINED = combined_levels()


def set_combined_map(measured):
    """measured: {d: {"miss_rate": q_miss, "false_alarm": lam_ph}} from the perception
    calibration. Degrees present in `measured` are overwritten; rates are made monotone
    in d and the intermediate degrees of DEG_LIST are filled by linear interpolation."""
    known = sorted(int(d) for d in measured if int(d) in COMBINED)
    if not known:
        return
    for d in known:
        COMBINED[d]["q_miss"] = float(measured[str(d)]["miss_rate"])
        COMBINED[d]["lam_ph"] = float(measured[str(d)].get("false_alarm", COMBINED[d]["lam_ph"]))
    for key in ("q_miss", "lam_ph"):
        vals = [COMBINED[d][key] for d in known]
        vals = [max(vals[:i + 1]) for i in range(len(vals))]        # monotone in d
        for d, v in zip(known, vals):
            COMBINED[d][key] = v
        for d in DEG_LIST:
            if d in known:
                continue
            lo = max((k for k in known if k <= d), default=None)
            hi = min((k for k in known if k >= d), default=None)
            if lo is None and hi is not None and hi > 0:
                # below the smallest measured degree: ramp linearly from 0 at d = 0
                COMBINED[d][key] = COMBINED[hi][key] * d / float(hi)
            elif lo is None:
                COMBINED[d][key] = COMBINED[hi][key]
            elif hi is None:
                COMBINED[d][key] = COMBINED[lo][key]
            else:
                t = (d - lo) / float(hi - lo)
                COMBINED[d][key] = COMBINED[lo][key] * (1.0 - t) + COMBINED[hi][key] * t

def cfg_from_degree(d):
    return dict(COMBINED[int(d)])

def cfg_is_off(cfg):
    return all(abs(v) < 1e-12 for v in cfg.values())

def aware_policy(f):
    """Tabulated response of the reference group; f = degradation degree in [0, 1]."""
    return dict(confirm=int(round(5 * f)), persist=int(round(4 * f)), eps_scale=1.0 + 3.0 * f)

# ---------------------------------------------------------------- world state
class View:
    """What the decision rule believes a task is."""
    __slots__ = ("id", "pos", "vel", "slow")
    def __init__(self, tid):
        self.id = tid; self.pos = np.zeros(2); self.vel = np.zeros(2); self.slow = 1.0

class State:
    def __init__(self, tasks, n_real, deg_rng):
        self.n_real = n_real
        self.deg_rng = deg_rng
        self.world = list(tasks)                    # real tasks, then phantoms (id == index)
        n = len(self.world)
        self.active = [True] * n
        self.visible = [True] * n
        self.ever = [True] * n
        self.vis_run = [0] * n
        self.lost_run = [0] * n
        self.life = [float("inf")] * n
        self.views = [View(j) for j in range(n)]
        self.hist = [[(t.pos.copy(), t.vel.copy())] for t in self.world]
        self.step = 0
        self.phantoms = 0

    # -- views -----------------------------------------------------------
    def _refresh(self, j, cfg):
        k = int(round(cfg["delay"] / C.DT))
        idx = self.hist[j][max(0, len(self.hist[j]) - 1 - k)]
        pos, vel = idx[0].copy(), idx[1].copy()
        if cfg["sigma"] > 0:
            pos = pos + self.deg_rng.normal(0.0, cfg["sigma"], 2)
        if cfg["velang"] > 0:
            a = math.radians(cfg["velang"])
            ca, sa = math.cos(a), math.sin(a)
            vel = np.array([ca * vel[0] - sa * vel[1], sa * vel[0] + ca * vel[1]])
        v = self.views[j]
        v.pos, v.vel = pos, vel

    def observe(self, cfg):
        """Detection flicker + view refresh. Called once per decision round."""
        for j in range(len(self.world)):
            if not self.active[j]:
                continue
            if self.visible[j]:
                if cfg["q_miss"] > 0 and self.deg_rng.random() < cfg["q_miss"]:
                    self.visible[j] = False; self.vis_run[j] = 0; self.lost_run[j] = 0
                else:
                    self.vis_run[j] += 1; self.lost_run[j] = 0
                    self._refresh(j, cfg)
            else:
                if self.deg_rng.random() < Q_DET:
                    self.visible[j] = True; self.ever[j] = True
                    self.vis_run[j] = 1; self.lost_run[j] = 0
                    self._refresh(j, cfg)
                else:
                    self.lost_run[j] += 1

    def candidates(self, policy):
        """Task ids the team may choose among (information-set constraint only)."""
        out = []
        for j in range(len(self.world)):
            if not self.active[j]:
                continue
            ok = self.visible[j]
            if policy["confirm"] > 0 and self.vis_run[j] < policy["confirm"]:
                ok = False
            if policy["persist"] > 0 and self.ever[j] and 0 < self.lost_run[j] <= policy["persist"]:
                ok = True
            if ok:
                out.append(j)
        return out

    # -- phantoms --------------------------------------------------------
    def spawn_phantoms(self, cfg):
        if cfg["lam_ph"] > 0 and self.deg_rng.random() < cfg["lam_ph"] * C.DT:
            tid = len(self.world)
            t = C.Task(tid, self.deg_rng)
            if self.n_real > 0 and self.deg_rng.random() < 0.5:
                base = self.world[int(self.deg_rng.integers(self.n_real))].pos
                t.pos = np.clip(base + self.deg_rng.normal(0.0, 10.0, 2), 2, C.FIELD - 2)
            th = self.deg_rng.uniform(0, 2 * math.pi)
            t.vel = 0.3 * np.array([math.cos(th), math.sin(th)])
            self.world.append(t)
            self.active.append(True); self.visible.append(False); self.ever.append(False)
            self.vis_run.append(0); self.lost_run.append(0)
            self.life.append(PHANTOM_LIFE); self.views.append(View(tid))
            self.hist.append([(t.pos.copy(), t.vel.copy())])
            self.phantoms += 1

# ---------------------------------------------------------------- decision under a view
def decision_with_view(robots, st, cfg, policy, stats, measure):
    """Best-response with degraded information. Lines marked (=) are identical to
    lppfg_core.step_lppfg; the only differences are the information set."""
    tv = st.views
    cand = st.candidates(policy)
    eps_h = C.EPS_H * policy.get("eps_scale", 1.0)
    saved = [(r, r.pos) for r in robots]
    for r in robots:                                          # self-localisation error
        if cfg["sigma"] > 0:
            r.pos = r.pos + st.deg_rng.normal(0.0, cfg["sigma"], 2)
    switched_any = False
    for r in robots:
        if not r.alive: continue
        cur = (r.role, r.task, r.m); U_cur = C.payoff(r, robots, tv)                 # (=)
        best, U_best = cur, U_cur
        cands = [(ro, tk, m) for ro in C.ROLE_FEAS[r.ptype] for tk in cand for m in C.SPEED_MODES]
        for ro, tk, m in cands:
            if (ro, tk, m) == cur: continue
            r.role, r.task, r.m = ro, tk, m
            U = C.payoff(r, robots, tv)                                            # (=)
            if U > U_best: best, U_best = (ro, tk, m), U                           # (=)
        gain = U_best - U_cur
        if gain > eps_h or (r.held > C.T_MIN and gain > 1e-9):
            r.role, r.task, r.m = best; r.held = 0; switched_any = True; stats["switches"] += 1
        else:
            r.role, r.task, r.m = cur; r.held += 1
        stats["msgs"] += len([o for o in robots if o.alive and o.id != r.id]) * 0.2  # (=)
    if measure:
        # Potential gap = |true cost - cost the team believes| for the very same strategies.
        #   believed cost: views (incl. phantoms), noisy own pose
        #   true cost    : true states, team terms over REAL tasks only (phantoms have no value)
        cost_view = _cost(robots, st.views, range(len(st.world)))
        for r, pos in saved:
            r.pos = pos
        real = range(st.n_real)
        cost_true = _cost(robots, st.world, real)
        stats["gap_sum"] += abs(cost_true - cost_view); stats["gap_n"] += 1
        # Realised regret under TRUE information: epsilon of the played profile
        reg = []
        for r in robots:
            if not r.alive: continue
            cur = (r.role, r.task, r.m); U_cur = _payoff_true(r, robots, st.world, real)
            U_best = U_cur
            for ro in C.ROLE_FEAS[r.ptype]:
                for tk in real:
                    for m in C.SPEED_MODES:
                        if (ro, tk, m) == cur: continue
                        r.role, r.task, r.m = ro, tk, m
                        U = _payoff_true(r, robots, st.world, real)
                        if U > U_best: U_best = U
            r.role, r.task, r.m = cur
            reg.append(U_best - U_cur)
        if reg:
            stats["reg_sum"] += float(np.mean(reg)); stats["reg_max"] = max(stats["reg_max"], float(np.max(reg)))
            stats["reg_n"] += 1
    else:
        for r, pos in saved:
            r.pos = pos
    return switched_any


def _cost(robots, task_objs, team_ids):
    """social cost with an explicit task set for the team terms (same algebra as
    lppfg_core.social_cost when the sets coincide)."""
    pc = sum(C.private_cost(r, task_objs[r.task]) for r in robots if r.alive)
    tc = sum(C.team_cost_tasks(robots, [task_objs[j] for j in team_ids]))
    return pc + tc


def _payoff_true(r, robots, task_objs, team_ids):
    others = [o for o in robots if o.alive and o.id != r.id]
    pc = C.private_cost(r, task_objs[r.task])
    tc = C.team_cost_tasks(others + [r], [task_objs[j] for j in team_ids])
    return -(pc + sum(tc))

def _inject_fault(robots, rng, stats):
    inter = [r for r in robots if r.alive and r.role == "INTERCEPT"]
    victim = (inter[0] if inter else rng.choice([r for r in robots if r.alive]))
    victim.alive = False
    stats["fault_step"] = stats["step"] * C.DT
    return victim


# ---------------------------------------------------------------- episode
def run_episode(n_tasks, seed, cfg, group="blind", loss=0.0, fault=False,
                n_uav=4, n_ugv=6, degree=0.0, force_view=False, fault_mode="fixed"):
    """Episode runner. Random streams of the world are identical to the reference
    runner (same seed => same world => paired comparisons). All degradation
    randomness comes from an independent stream. fault_mode="fixed" injects the
    failure at T/3 (the original protocol); "first_done" injects it when the
    first task completes, so every episode is necessarily mid-mission."""
    view_path = force_view or not cfg_is_off(cfg)
    policy = aware_policy(degree / 100.0) if group == "aware" else dict(confirm=0, persist=0, eps_scale=1.0)
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    N = n_uav + n_ugv
    robots = [C.Robot(i, "UAV", rng) for i in range(n_uav)] + [C.Robot(i, "UGV", rng) for i in range(n_uav, N)]
    tasks = [C.Task(i, rng) for i in range(n_tasks)]
    n_real = n_tasks
    stats = dict(switches=0, msgs=0.0, evals=0, min_dist=float("inf"), collision=False,
                 fault_recovered=None, fault_step=None,
                 gap_sum=0.0, gap_n=0, reg_sum=0.0, reg_max=0.0, reg_n=0, fault_cov=[])
    st = State(tasks, n_tasks, np.random.default_rng([seed, 20261201]))
    round_idx = 0; victim = None; done_t = None
    stats["step"] = 0
    for step in range(C.STEPS):
        stats["step"] = step
        if fault and fault_mode == "fixed" and step == C.FAULT_STEP:
            victim = _inject_fault(robots, rng, stats)
        if step % C.DECIDE_EVERY == 0:
            alive = [r for r in robots if r.alive]
            upd = [r for r in alive if rng.random() >= loss]
            skipped = [r for r in alive if r not in upd]
            if view_path:
                st.observe(cfg)
                decision_with_view(upd, st, cfg, policy, stats, measure=view_path)
            else:
                C.step_lppfg(upd, tasks, rng, stats)
            for r in skipped: r.held += 1
            if fault and victim is not None:
                missing = [t.id for t in tasks if not t.done and
                           not any(r.alive and r.role == "INTERCEPT" and r.task == t.id for r in robots)]
                stats["fault_cov"].append((step, sum(1 for t in tasks if not t.done), missing))
                if stats["fault_recovered"] is None and not missing:
                    stats["fault_recovered"] = (step * C.DT) - stats["fault_step"]
            round_idx += 1
        st.spawn_phantoms(cfg)
        for j, t in enumerate(st.world):
            if not st.active[j]:
                st.hist[j].append(st.hist[j][-1]); continue
            if j < n_real and t.done:
                st.hist[j].append(st.hist[j][-1]); continue
            near = any(r.alive and r.role == "DRIVE" and r.task == j
                       and np.linalg.norm(r.pos - t.pos) < 8 for r in robots)
            t.slow = 0.5 if near else 1.0
            t.step(rng if j < n_real else st.deg_rng)
            if j >= n_real:
                st.life[j] -= C.DT
                if st.life[j] <= 0:
                    st.active[j] = False; st.visible[j] = False
            st.hist[j].append((t.pos.copy(), t.vel.copy()))
        for r in robots:
            if not r.alive: continue
            v = C.motion_cmd(r, st.world, robots)
            r.energy += r.c * np.linalg.norm(v) * C.DT * r.m
            r.pos = np.clip(r.pos + v * C.DT, 0, C.FIELD); r.traj.append(r.pos.copy())
        al = [r for r in robots if r.alive]
        for i, a in enumerate(al):
            for b in al[i + 1:]:
                d = float(np.linalg.norm(a.pos - b.pos))
                if d < stats["min_dist"]: stats["min_dist"] = d
        if stats["min_dist"] < C.D_SAFE: stats["collision"] = True
        for t in tasks:
            if t.done: continue
            if any(r.alive and r.role == "INTERCEPT" and r.task == t.id
                   and np.linalg.norm(r.pos - t.pos) < C.R_S for r in robots):
                flanked = any(r.alive and r.role == "FLANK" and r.task == t.id
                              and np.linalg.norm(r.pos - t.pos) < C.R_F for r in robots)
                t.service += C.DT * (1.0 if flanked else 0.35)
                if t.service >= C.SERVICE_TIME:
                    t.done = True; t.done_t = step * C.DT
                    if fault and fault_mode == "first_done" and victim is None:
                        victim = _inject_fault(robots, rng, stats)
        if all(t.done for t in tasks):
            done_t = step * C.DT; break
    u_score = sum(t.u for t in tasks if t.done) / sum(t.u for t in tasks)
    out = dict(n_tasks=n_tasks, seed=seed,
               completion=sum(t.done for t in tasks) / len(tasks), u_score=u_score,
               makespan=(done_t if done_t else C.STEPS * C.DT),
               energy=sum(r.energy for r in robots),
               switches=stats["switches"], msgs=stats["msgs"] / max(round_idx, 1),
               evals=stats["evals"], min_dist=stats["min_dist"], collision=stats["collision"],
               mttr=stats["fault_recovered"] if fault else None)
    out["phi_gap"] = stats["gap_sum"] / stats["gap_n"] if stats["gap_n"] else 0.0
    out["regret_mean"] = stats["reg_sum"] / stats["reg_n"] if stats["reg_n"] else 0.0
    out["regret_max"] = stats["reg_max"]
    out["phantoms"] = st.phantoms
    out["fault_cov"] = stats["fault_cov"] if fault else None
    return out
