# -*- coding: utf-8 -*-
"""
lppfg_core.py -- the system under test, copied VERBATIM.

Source: lp-pfg/simulation/run_experiments.py (commit of 2026-11-05), lines 19-333.
Every constant, class and function below is byte-for-byte the original LP-PFG
decision rule and kinematic world. NOTHING in this file may be edited: it is the
specimen. Degradation is injected only through the information the rule reads
(see sim.py). `regression_test.py` re-produces the original results_v2.csv rows
with this file, which proves the copy is faithful.
"""
import math
import numpy as np

# ---------------- configuration (original) ----------------
FIELD      = 120.0
DT         = 0.5
STEPS      = 500                 # 250 s
DECIDE_EVERY = 5                 # 2.5 s per decision round
REPLAN_ROUNDS = 10               # baselines re-plan every 10 rounds (25 s)
D_SAFE, R_S, SERVICE_TIME = 2.0, 3.5, 20.0
R_F        = 6.0
K_SEP      = 1.5
EPS_H, T_MIN, T_EQ = 0.05, 4, 3
ALPHA, BETA, DELTA = 5.0, 120.0, 60.0
W_TIME, W_E = 0.5, 1.0
SPEED_MODES = (0.5, 0.75, 1.0)
UAV = dict(vmax=3.0, c=1.5); UGV = dict(vmax=1.5, c=0.8)
QUOTA = {"DRIVE": 1, "FLANK": 2, "INTERCEPT": 2}
ROLE_FEAS = {"UAV": ("DRIVE", "INTERCEPT", "STANDBY"),
             "UGV": ("FLANK", "INTERCEPT", "STANDBY")}
FAULT_STEP = STEPS // 3

class Robot:
    __slots__ = ("id","ptype","spec","pos","v","role","task","m","held","side",
                 "energy","traj","alive")
    def __init__(self, rid, ptype, rng):
        self.id, self.ptype = rid, ptype
        self.spec = UAV if ptype=="UAV" else UGV
        self.pos = np.array([rng.uniform(5, FIELD-5), rng.uniform(5, FIELD-5)])
        self.v = np.zeros(2); self.role="STANDBY"; self.task=0; self.m=1.0
        self.held = T_MIN+1; self.side = rng.choice([-1,1])
        self.energy = 0.0; self.traj=[self.pos.copy()]; self.alive=True
    @property
    def vmax(self): return self.spec["vmax"]
    @property
    def c(self):    return self.spec["c"]

class Task:
    __slots__=("id","pos","vel","u","service","done","done_t","slow")
    def __init__(self, tid, rng):
        self.id=tid
        self.pos=np.array([rng.uniform(15,FIELD-15), rng.uniform(15,FIELD-15)])
        th=rng.uniform(0,2*math.pi)
        self.vel=0.8*np.array([math.cos(th),math.sin(th)])
        self.u=1.0; self.service=0.0; self.done=False; self.done_t=None; self.slow=1.0
    def step(self, rng):
        if rng.random()<0.04:
            th=rng.uniform(0,2*math.pi); self.vel=0.8*np.array([math.cos(th),math.sin(th)])
        self.pos=self.pos+self.vel*self.slow*DT
        for k in (0,1):
            if not 2<self.pos[k]<FIELD-2:
                self.vel[k]*=-1; self.pos[k]=float(np.clip(self.pos[k],2,FIELD-2))
        self.u=max(0.0, self.u-0.0015)   # urgency decay

def anchor(r, task):
    g,tv=task.pos,task.vel
    if r.role=="DRIVE": return g
    if r.role=="FLANK":
        n=np.array([-tv[1],tv[0]])/(np.linalg.norm(tv)+1e-6)
        return g+r.side*R_F*n
    if r.role=="INTERCEPT":
        tgo=np.linalg.norm(g-r.pos)/(r.vmax+1e-6)
        return g+tv*0.8*tgo
    return r.pos

def motion_cmd(r, tasks, robots):
    v=np.zeros(2)
    t=tasks[r.task] if not r.role=="STANDBY" else None
    if t is not None:
        a=anchor(r,t); d=a-r.pos; n=np.linalg.norm(d)
        if n>0.3: v=r.vmax*d/n
    for o in robots:
        if not o.alive or o.id==r.id: continue
        diff=r.pos-o.pos; dist=np.linalg.norm(diff)
        if dist<D_SAFE*2.0: v+=K_SEP*diff/(dist**2+1e-6)*10
    sp=r.vmax*r.m; n=np.linalg.norm(v)
    return v/n*sp if n>sp else v

def path_est(r, task):
    if r.role=="STANDBY": return 0.0
    return float(np.linalg.norm(anchor(r,task)-r.pos))

def private_cost(r, task):
    D=path_est(r,task)
    return W_TIME*D/(r.m*r.vmax+1e-6)+W_E*r.c*D*r.m

def team_cost_tasks(robots, tasks):
    """returns per-task team penalty list (cov, unfill, redundancy per task)"""
    pen=[]
    for t in tasks:
        cnt={k:0 for k in QUOTA}
        for r in robots:
            if r.alive and r.task==t.id and r.role in cnt: cnt[r.role]+=1
        red=sum(max(0,cnt[k]-q) for k,q in QUOTA.items())
        cov=0.0 if cnt["INTERCEPT"]>0 else 1.0
        unf=sum(max(0,q-cnt[k]) for k,q in QUOTA.items())
        pen.append(ALPHA*red+BETA*cov+DELTA*unf)
    return pen

def social_cost(robots, tasks):
    pc=sum(private_cost(r,tasks[r.task]) for r in robots if r.alive)
    tc=sum(team_cost_tasks(robots,tasks))
    return pc+tc

def payoff(r, robots, tasks):
    others=[o for o in robots if o.alive and o.id!=r.id]
    pc=private_cost(r,tasks[r.task])
    tc=team_cost_tasks(others+[r],tasks)
    return -(pc+sum(tc))

# ---------------- strategy: LP-PFG (original decision rule) ----------------
def step_lppfg(robots, tasks, rng, stats):
    switched_any=False
    for r in robots:
        if not r.alive: continue
        cur=(r.role,r.task,r.m); U_cur=payoff(r,robots,tasks)
        best,U_best=cur,U_cur
        cands=[(ro,tk,m) for ro in ROLE_FEAS[r.ptype] for tk in range(len(tasks)) for m in SPEED_MODES]
        for ro,tk,m in cands:
            if (ro,tk,m)==cur: continue
            r.role,r.task,r.m=ro,tk,m
            U=payoff(r,robots,tasks)
            if U>U_best: best,U_best=(ro,tk,m),U
        gain=U_best-U_cur
        if gain>EPS_H or (r.held>T_MIN and gain>1e-9):
            r.role,r.task,r.m=best; r.held=0; switched_any=True; stats["switches"]+=1
        else:
            r.role,r.task,r.m=cur; r.held+=1
        stats["msgs"]+=len([o for o in robots if o.alive and o.id!=r.id])*0.2
    return switched_any

# ---------------- reference episode runner (original, LP-PFG path only) ----------------
def run_episode_reference(n_tasks, seed, fault=False, n_uav=4, n_ugv=6, loss=0.0):
    """Verbatim LP-PFG branch of the original run_episode(method='LPPFG', ...).
    Kept as the regression anchor for the degraded runner in sim.py."""
    rng=np.random.default_rng(seed)
    np.random.seed(seed)
    N=n_uav+n_ugv
    robots=[Robot(i,"UAV",rng) for i in range(n_uav)]+[Robot(i,"UGV",rng) for i in range(n_uav,N)]
    tasks=[Task(i,rng) for i in range(n_tasks)]
    stats=dict(switches=0,msgs=0.0,evals=0,min_dist=float("inf"),collision=False,
               fault_recovered=None,fault_step=None)
    made_plan=[False]*len(robots)
    round_idx=0
    victim=None
    done_t=None
    for step in range(STEPS):
        if fault and step==FAULT_STEP:
            inter=[r for r in robots if r.alive and r.role=="INTERCEPT"]
            victim=(inter[0] if inter else rng.choice([r for r in robots if r.alive]))
            victim.alive=False; stats["fault_step"]=step*DT
        if step%DECIDE_EVERY==0:
            alive=[r for r in robots if r.alive]
            upd=[r for r in alive if rng.random()>=loss]
            skipped=[r for r in alive if r not in upd]
            step_lppfg(upd,tasks,rng,stats)
            for r in skipped: r.held+=1
            if fault and stats["fault_recovered"] is None and victim is not None:
                if all(any(r.alive and r.role=="INTERCEPT" and r.task==t.id for r in robots)
                       for t in tasks if not t.done):
                    stats["fault_recovered"]=(step*DT)-stats["fault_step"]
            round_idx+=1
        for t in tasks:
            if t.done: continue
            near=any(r.alive and r.role=="DRIVE" and r.task==t.id
                     and np.linalg.norm(r.pos-t.pos)<8 for r in robots)
            t.slow=0.5 if near else 1.0
            t.step(rng)
        for r in robots:
            if not r.alive: continue
            v=motion_cmd(r,tasks,robots)
            r.energy+=r.c*np.linalg.norm(v)*DT*r.m
            r.pos=np.clip(r.pos+v*DT,0,FIELD); r.traj.append(r.pos.copy())
        al=[r for r in robots if r.alive]
        for i,a in enumerate(al):
            for b in al[i+1:]:
                d=float(np.linalg.norm(a.pos-b.pos))
                if d<stats["min_dist"]: stats["min_dist"]=d
        if stats["min_dist"]<D_SAFE: stats["collision"]=True
        for t in tasks:
            if t.done: continue
            if any(r.alive and r.role=="INTERCEPT" and r.task==t.id
                   and np.linalg.norm(r.pos-t.pos)<R_S for r in robots):
                flanked = any(r.alive and r.role=="FLANK" and r.task==t.id
                              and np.linalg.norm(r.pos-t.pos)<R_F for r in robots)
                t.service += DT * (1.0 if flanked else 0.35)
                if t.service>=SERVICE_TIME:
                    t.done=True; t.done_t=step*DT
        if all(t.done for t in tasks):
            done_t=step*DT; break
    u_score=sum(t.u for t in tasks if t.done)/sum(t.u for t in tasks)
    return dict(scenario=("S3" if fault else "S1"),method="LPPFG",n_tasks=n_tasks,seed=seed,
                completion=sum(t.done for t in tasks)/len(tasks),
                u_score=u_score,
                makespan=(done_t if done_t else STEPS*DT),
                energy=sum(r.energy for r in robots),
                switches=stats["switches"],msgs=stats["msgs"]/max(round_idx,1),
                evals=stats["evals"],min_dist=stats["min_dist"],
                collision=stats["collision"],
                mttr=stats["fault_recovered"] if fault else None)
