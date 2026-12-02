# -*- coding: utf-8 -*-
"""
analyze.py -- turns results/raw.csv into tables, figures and the narrative verdict.

Pre-registered decision rules (fixed BEFORE looking at the data). Terminology follows
TERMINOLOGY.md: "blind" = degradation-blind group, "reference" = tabulated degradation-aware
reference strategy (not a contribution, not an upper bound).
  * a degradation type has a significant effect at a level if, against the matched d=0 baseline,
    completion rate OR makespan differs with Wilcoxon p < 0.05 and paired Cliff's |delta| >= 0.3;
  * the smallest d with a significant blind-vs-reference difference is reported for each
    (tasks, loss) -- reported for completeness, NOT a critical degree;
  * the degradation onset is the smallest d at which the blind group differs from its
    own d=0 baseline at the same loss.
Every comparison is paired by seed (same world). No scipy / pandas needed.
"""
import csv, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import stats

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw.csv")

P_MIN, DELTA_MIN = 0.05, 0.30
INTF = {"level", "degree", "n_tasks", "seed", "n_uav", "n_ugv"}
BOOLF = {"fault", "collision"}
UNITS = {"noise": "position error sigma (m)", "delay": "observation latency (s)",
         "velbias": "heading estimation error (deg)",          "phantom": "false-detection arrival rate (1/s)",
         "miss": "per-round detection loss probability"}
GLAB = {"blind": "blind", "aware": "reference"}
CHANNELS = ["noise", "delay", "velbias", "phantom", "miss"]


# ------------------------------------------------------------------ io
def load():
    rows = []
    with open(RAW, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if v == "" or v is None:
                    d[k] = None
                elif k in INTF:
                    d[k] = int(float(v))
                elif k in BOOLF:
                    d[k] = (v == "True")
                elif k in ("channel", "group", "part"):
                    d[k] = v
                else:
                    d[k] = float(v)
            rows.append(d)
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def col(rows, m):
    v = [r[m] for r in rows if r[m] is not None]
    return v


def ms(v):
    if not v:
        return "n/a"
    return "%.3f±%.3f" % (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def mean(rows, m):
    v = col(rows, m)
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ paired comparison
def cmp_rows(x, y, m):
    """Paired by seed: x vs y on metric m. Returns None if fewer than 6 pairs."""
    ymap = {r["seed"]: r for r in y}
    xs, ys = [], []
    for r in x:
        o = ymap.get(r["seed"])
        if o is not None and r[m] is not None and o[m] is not None:
            xs.append(r[m]); ys.append(o[m])
    if len(xs) < 6:
        return None
    c = stats.compare(xs, ys)
    c["sig"] = (not math.isnan(c["p"])) and c["p"] < P_MIN and abs(c["delta"]) >= DELTA_MIN
    c["n"] = len(xs)
    return c


def fmt(c):
    if c is None:
        return "n/a"
    return "%sΔ=%+.3f [%+.3f,%+.3f] p=%.1e δ=%+.2f" % (
        "*" if c["sig"] else "", c["diff"], c["ci_lo"], c["ci_hi"], c["p"], c["delta"])


def sig(c):
    return bool(c and c["sig"])


# ------------------------------------------------------------------ parts
def part_a(rows, L, F):
    L.append("\n## Part A — single-type sweeps (degradation-blind group; paired against the shared d = 0 baseline)\n")
    base_all = sel(rows, part="A", channel="none")
    L.append("Baseline (no degradation): " + "; ".join(
        "%d tasks: completion %s, makespan %s" % (
            nt, ms(col(sel(base_all, n_tasks=nt), "completion")), ms(col(sel(base_all, n_tasks=nt), "makespan")))
        for nt in (3, 5, 8)) + "\n")
    L.append("`*` = significant under the pre-registered rule (Wilcoxon p < %.2f and paired Cliff's |δ| ≥ %.1f, matched seeds).\n"
             % (P_MIN, DELTA_MIN))
    verdict = {}
    for ch in CHANNELS:
        cr = sel(rows, part="A", channel=ch)
        if not cr:
            continue
        levels = sorted({r["level"] for r in cr})
        vals = {r["level"]: r["value"] for r in cr}
        L.append("\n### A.%s — %s\n" % (ch, UNITS[ch]))
        L.append("| level | value | tasks | completion | vs base | makespan | vs base | switches | potential gap | regret |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        bite = None
        for lv in levels:
            for nt in (3, 5, 8):
                x = sel(cr, level=lv, n_tasks=nt); y = sel(base_all, n_tasks=nt)
                if not x:
                    continue
                c1, c2 = cmp_rows(x, y, "completion"), cmp_rows(x, y, "makespan")
                if bite is None and (sig(c1) or sig(c2)):
                    bite = lv
                L.append("| %d | %g | %d | %s | %s | %s | %s | %s | %.2f | %.2f |" % (
                    lv, vals[lv], nt, ms(col(x, "completion")), fmt(c1), ms(col(x, "makespan")), fmt(c2),
                    ms(col(x, "switches")), mean(x, "phi_gap"), mean(x, "regret_mean")))
        verdict[ch] = bite
        L.append("\n**Verdict: %s**\n" % (
            "no level has a significant effect — completion and makespan stay indistinguishable from baseline" if bite is None
            else "first significant effect at level %d (%s = %g)" % (bite, UNITS[ch], vals[bite])))
        F.append(("A", ch))
    return verdict


def deg_list(rows, part="B"):
    """combined degrees actually present in the data (ascending)"""
    return sorted({r["degree"] for r in sel(rows, part=part, channel="combined")})


def part_b(rows, L, F):
    L.append("\n## Part B — combined degradation: d × packet loss × tasks × group\n")
    L.append("blind = degradation-blind group; reference = tabulated degradation-aware reference strategy. `vs base` = blind(d) against its own d = 0 "
             "baseline at the same loss; `blind vs reference` = the two groups at the same d. All paired by seed.\n")
    dstar, onset = {}, {}
    D_ALL = deg_list(rows)
    for nt in (3, 5, 8):
        for loss in (0.0, 0.10, 0.20, 0.30):
            base = sel(rows, part="A", channel="none", n_tasks=nt) if loss == 0.0 else \
                sel(rows, part="B", channel="none", n_tasks=nt, loss=loss)
            ds = [d for d in D_ALL if sel(rows, part="B", n_tasks=nt, loss=loss, degree=d, group="blind")]
            if not ds:
                continue
            L.append("\n### %d tasks, packet loss %d%%\n" % (nt, int(round(loss * 100))))
            L.append("| d | group | completion | vs base | makespan | vs base | blind vs reference: completion | blind vs reference: makespan | potential gap | regret |")
            L.append("|---|---|---|---|---|---|---|---|---|---|")
            d_s, o_s = None, None
            for d in ds:
                xb = sel(rows, part="B", n_tasks=nt, loss=loss, degree=d, group="blind")
                xa = sel(rows, part="B", n_tasks=nt, loss=loss, degree=d, group="aware")
                if not xb:
                    continue
                cb1 = cmp_rows(xb, base, "completion") if base else None
                cb2 = cmp_rows(xb, base, "makespan") if base else None
                c1 = cmp_rows(xb, xa, "completion") if xa else None
                c2 = cmp_rows(xb, xa, "makespan") if xa else None
                if o_s is None and (sig(cb1) or sig(cb2)):
                    o_s = d
                if d_s is None and (sig(c1) or sig(c2)):
                    d_s = d
                L.append("| %d | blind | %s | %s | %s | %s | %s | %s | %.2f | %.2f |" % (
                    d, ms(col(xb, "completion")), fmt(cb1), ms(col(xb, "makespan")), fmt(cb2), fmt(c1), fmt(c2),
                    mean(xb, "phi_gap"), mean(xb, "regret_mean")))
                if xa:
                    L.append("| %d | reference | %s | — | %s | — | (ref) | (ref) | %.2f | %.2f |" % (
                        d, ms(col(xa, "completion")), ms(col(xa, "makespan")), mean(xa, "phi_gap"), mean(xa, "regret_mean")))
            dstar[(nt, loss)] = d_s; onset[(nt, loss)] = o_s
            L.append("\n**smallest d with a significant blind-vs-reference difference: %s ; degradation onset (blind(d) ≠ d = 0): %s**\n" % (
                ("%d%%" % d_s) if d_s else "none within 80%", ("%d%%" % o_s) if o_s else "none within 80%"))
    F.append(("B", "matrix"))
    return dstar, onset


def part_b2(rows, L, F):
    L.append("\n## Part B2 — combined degradation with a robot failure at T/3 (5 tasks)\n")
    L.append("MTTR is over episodes in which coverage was restored; n_rec = such episodes / total.\n")
    L.append("| d | group | completion | blind vs reference: completion | MTTR (s) | n_rec | blind vs reference: MTTR | makespan |")
    L.append("|---|---|---|---|---|---|---|---|")
    for d in sorted({r["degree"] for r in sel(rows, part="B2")}):
        xb = sel(rows, part="B2", degree=d, group="blind"); xa = sel(rows, part="B2", degree=d, group="aware")
        if not xb:
            continue
        mtb = [r["mttr"] for r in xb if r["mttr"] is not None]
        c1 = cmp_rows(xb, xa, "completion") if xa else None
        cmt = cmp_rows(xb, xa, "mttr") if xa else None
        L.append("| %d | blind | %s | %s | %s | %d/%d | %s | %s |" % (
            d, ms(col(xb, "completion")), fmt(c1), ms(mtb) if mtb else "never restored", len(mtb), len(xb), fmt(cmt),
            ms(col(xb, "makespan"))))
        if xa:
            mta = [r["mttr"] for r in xa if r["mttr"] is not None]
            L.append("| %d | reference | %s | (ref) | %s | %d/%d | (ref) | %s |" % (
                d, ms(col(xa, "completion")), ms(mta) if mta else "never restored", len(mta), len(xa), ms(col(xa, "makespan"))))
    F.append(("B2", "fault"))


def part_c(rows, L, F):
    L.append("\n## Part C — scale-up to 50 robots (20 UAV + 30 UGV, 8 tasks)\n")
    L.append("| d | group | completion | blind vs reference: completion | makespan | blind vs reference: makespan | switches |")
    L.append("|---|---|---|---|---|---|---|")
    for d in (0, 40, 80):
        xb = sel(rows, part="C", degree=d, group="blind"); xa = sel(rows, part="C", degree=d, group="aware")
        if not xb:
            continue
        c1 = cmp_rows(xb, xa, "completion") if xa else None
        c2 = cmp_rows(xb, xa, "makespan") if xa else None
        L.append("| %d | blind | %s | %s | %s | %s | %s |" % (
            d, ms(col(xb, "completion")), fmt(c1), ms(col(xb, "makespan")), fmt(c2), ms(col(xb, "switches"))))
        if xa:
            L.append("| %d | reference | %s | (ref) | %s | (ref) | %s |" % (
                d, ms(col(xa, "completion")), ms(col(xa, "makespan")), ms(col(xa, "switches"))))
    F.append(("C", "scale"))


# ------------------------------------------------------------------ figures
def curve(rows_list, m):
    """rows_list: list of row-lists -> (means, sds) ignoring empty"""
    mu, sd = [], []
    for x in rows_list:
        v = col(x, m)
        mu.append(float(np.mean(v)) if v else float("nan"))
        sd.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    return np.array(mu), np.array(sd)


def figures(rows, F):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    marks = {3: "o", 5: "s", 8: "^"}
    for part, name in F:
        if part == "A" and name != "matrix":
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
            cr = sel(rows, part="A", channel=name)
            levels = sorted({r["level"] for r in cr})
            xs = [next(r["value"] for r in cr if r["level"] == lv) for lv in levels]
            for ax, m in zip(axes, ["completion", "makespan", "phi_gap"]):
                for nt, mk in marks.items():
                    mu, sd = curve([sel(cr, level=lv, n_tasks=nt) for lv in levels], m)
                    ax.errorbar(xs, mu, yerr=sd, marker=mk, capsize=3, label="%d tasks" % nt)
                    b = col(sel(rows, part="A", channel="none", n_tasks=nt), m)
                    if b:
                        ax.axhline(float(np.mean(b)), ls="--", lw=0.8, color="gray")
                ax.set_xlabel(UNITS[name]); ax.set_ylabel(m)
            axes[0].set_ylim(0, 1.05); axes[0].legend(fontsize=8)
            fig.suptitle("Part A: %s sweep (dashed = d = 0 baseline)" % name)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
            if part == "B":
                D = deg_list(rows)
                ds = [d for d in D if sel(rows, part="B", n_tasks=5, loss=0.0, degree=d, group="blind")]
                for ax, m in zip(axes, ["completion", "makespan", "phi_gap"]):
                    for nt, mk in marks.items():
                        for g, ls in (("blind", "-"), ("aware", ":")):
                            if not ds or not sel(rows, part="B", n_tasks=nt, loss=0.0, degree=ds[0], group=g):
                                continue
                            mu, sd = curve([sel(rows, part="B", n_tasks=nt, loss=0.0, degree=d, group=g) for d in ds], m)
                            ax.errorbar(ds, mu, yerr=sd, marker=mk, ls=ls, capsize=3, label="%d tasks, %s" % (nt, GLAB[g]))
                    ax.set_xlabel("degradation degree d (%)"); ax.set_ylabel(m)
                axes[0].legend(fontsize=7, ncol=2); axes[0].set_ylim(0, 1.05)
                fig.suptitle("Part B: combined degradation, 0% packet loss (solid = blind, dotted = reference)")
            else:
                ds = sorted({r["degree"] for r in sel(rows, part=part)})
                for ax, m in zip(axes, ["completion", "makespan", "regret_mean"]):
                    for g, mk in (("blind", "o"), ("aware", "s")):
                        if not sel(rows, part=part, degree=ds[0], group=g):
                            continue
                        mu, sd = curve([sel(rows, part=part, degree=d, group=g) for d in ds], m)
                        ax.errorbar(ds, mu, yerr=sd, marker=mk, capsize=3, label=GLAB[g])
                    ax.set_xlabel("degradation degree d (%)"); ax.set_ylabel(m)
                axes[0].legend(fontsize=8)
                fig.suptitle("Part %s%s" % (part, " (5 tasks, fault at T/3)" if part == "B2" else " (50 robots, 8 tasks)"))
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "fig_%s_%s.png" % (part, name)), dpi=300); plt.close(fig)
    if sel(rows, part="B"):
        D = deg_list(rows)
        M = np.full((3, len(D)), np.nan)
        for i, nt in enumerate((3, 5, 8)):
            for j, d in enumerate(D):
                x = sel(rows, part="B", n_tasks=nt, loss=0.0, degree=d, group="blind")
                if x:
                    M[i, j] = mean(x, "completion")
        fig, ax = plt.subplots(figsize=(7.5, 3))
        im = ax.imshow(M, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(D))); ax.set_xticklabels([str(d) for d in D])
        ax.set_yticks(range(3)); ax.set_yticklabels(["3 tasks", "5 tasks", "8 tasks"])
        for i in range(3):
            for j in range(len(D)):
                if not math.isnan(M[i, j]):
                    ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=9)
        ax.set_xlabel("degradation degree d (%)  (blind group, 0% packet loss)")
        fig.colorbar(im, ax=ax, label="completion rate")
        fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_B_completion_heat.png"), dpi=300); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    if not os.path.exists(RAW):
        print("no results yet:", RAW); return
    rows = load()
    L = ["# Degradation benchmark — results summary", "",
         "Generated by analyze.py from `results/raw.csv` (%d episodes). Cells give mean ± SD over seeds. Comparisons are "
         "paired by seed (same world): Δ = mean difference with bootstrap 95%% CI, Wilcoxon p, paired Cliff's δ. "
         "`*` marks significance under the pre-registered rule." % len(rows), "",
         "Episodes per part: " + ", ".join("%s=%d" % (p, len(sel(rows, part=p))) for p in ("A", "B", "B2", "C") if sel(rows, part=p))]
    F = []
    verdict = part_a(rows, L, F) if sel(rows, part="A") else {}
    dstar, onset = part_b(rows, L, F) if sel(rows, part="B") else ({}, {})
    if sel(rows, part="B2"):
        part_b2(rows, L, F)
    if sel(rows, part="C"):
        part_c(rows, L, F)
    V = ["\n## Verdict (pre-registered rules)\n"]
    if verdict:
        biting = [c for c in CHANNELS if verdict.get(c) is not None]
        V.append("- Degradation types with a significant effect within the swept range: " + (
            ", ".join("%s (from level %d, %s = %s)" % (c, verdict[c], UNITS[c], level_value(c, verdict[c])) for c in biting)
            if biting else "NONE") + ".")
        V.append("- Degradation types with no significant effect: " + (", ".join(c for c in CHANNELS if verdict.get(c) is None) or "none") + ".")
    if dstar:
        V.append("- Smallest d with a significant blind-vs-reference difference (NOT a critical degree; the reference strategy "
                 "showed no consistent gain): " + "; ".join(
            "%d tasks / %d%% loss: %s" % (k[0], int(k[1] * 100), ("%d%%" % v) if v else "none") for k, v in dstar.items()))
        V.append("- Degradation onset (blind(d) ≠ d = 0): " + "; ".join(
            "%d tasks / %d%% loss: %s" % (k[0], int(k[1] * 100), ("%d%%" % v) if v else "none") for k, v in onset.items()))
    N = ["\n## Numbers for the manuscript placeholders\n", "| placeholder | meaning | value |", "|---|---|---|"]

    def cell(ph, meaning, v):
        N.append("| %s | %s | %s |" % (ph, meaning, v))

    b5 = sel(rows, part="A", channel="none", n_tasks=5)
    if b5:
        cell("baseline", "d = 0, 5 tasks: completion / makespan",
             "%s / %s" % (ms(col(b5, "completion")), ms(col(b5, "makespan"))))
    for d in (deg_list(rows) or []):
        xb = sel(rows, part="B", n_tasks=5, loss=0.0, degree=d, group="blind")
        if xb:
            c = cmp_rows(xb, b5, "completion")
            cell("d = %d%%" % d, "5 tasks, 0%% loss, blind: completion / makespan / potential gap / regret / vs d = 0",
                 "%s / %s / %.2f / %.2f / %s" % (ms(col(xb, "completion")), ms(col(xb, "makespan")),
                                               mean(xb, "phi_gap"), mean(xb, "regret_mean"), fmt(c)))
    for c in CHANNELS:
        if verdict.get(c) is not None:
            cell("first biting level of %s" % c, "level %d" % verdict[c], level_value(c, verdict[c]))
    with open(os.path.join(RES, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L + V + N) + "\n")
    try:
        figures(rows, F)
    except Exception as e:
        print("figures failed:", repr(e))
    print("\n".join(V))
    print("\nwritten:", os.path.join(RES, "SUMMARY.md"))


def level_value(ch, lv):
    import sim
    return "%g" % sim.SINGLE[ch][1][lv]


if __name__ == "__main__":
    main()
