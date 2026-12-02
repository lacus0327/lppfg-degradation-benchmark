# -*- coding: utf-8 -*-
"""
calibrate_degradation.py -- measures how perception quality of the team's own field
recognition model decays with controlled illumination / occlusion degradation, and
converts the curves into the miss / false-alarm rates that the coordination
benchmark uses for each degradation degree d.

Model  : the weights of the tillage-robot paper (CWFID, crop/weed instance segmentation)
Data   : CWFID field images with pixel-level crop/weed annotations (official test split
         is reported as the main result; all images are reported as a robustness check)
Degrade: six operators x 4 intensities + clean:
         brightness, overexposure, gamma, contrast, blur, occlusion
Metrics: pixel IoU (vegetation), strict instance miss rate (IoU < 0.5), loose miss rate
         (no prediction covers >= 20% of the plant), false-alarm rate (predictions that
         do not correspond to any plant), mean prediction confidence

Outputs (next to this script):
  calibration_curves.csv   one row per (model, split, operator, level, image-set mean)
  calibration_map.json     per d in {20,40,60,80}: operator intensity that causes a
                           relative IoU loss of d, with the miss / false-alarm rates there,
                           and the `combined` entry consumed by run_all.py

Usage:
  python calibrate_degradation.py --weights <best.pt> [--weights <baseline best.pt> ...]
         --data <CWFID dir with images/ annotations/> [--imgsz 416] [--device cpu]
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
import cv2
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

OPERATORS = {
    # name: (unit label, intensities at levels 1..4)
    "brightness":   ("brightness gain",     [0.60, 0.40, 0.25, 0.12]),
    "overexposure":  ("brightness gain",     [1.40, 1.80, 2.40, 3.20]),
    "gamma":         ("exponent",            [1.60, 2.20, 3.00, 4.00]),
    "contrast":      ("contrast gain",       [0.60, 0.40, 0.25, 0.12]),
    "blur":          ("Gaussian sigma (px)", [2.0, 4.0, 7.0, 11.0]),
    "occlusion":     ("occluded area (%)",   [15, 30, 45, 60]),
}
DEGREES = (20, 40, 60, 80)
Q_DET = 0.5          # must equal sim.Q_DET
MIN_AREA = 80         # same minimum plant size as the training label preparation


# ------------------------------------------------------------------ degradation operators
def degrade(img, op, lv, rng):
    """img: HxWx3 uint8 (RGB). Returns a degraded copy. Level 0 = clean."""
    if lv == 0:
        return img
    p = OPERATORS[op][1][lv - 1]
    x = img.astype(np.float32)
    if op in ("brightness", "overexposure"):
        x = x * p
    elif op == "gamma":
        x = 255.0 * np.power(x / 255.0, p)
    elif op == "contrast":
        m = float(x.mean())
        x = m + p * (x - m)
    elif op == "blur":
        return cv2.GaussianBlur(img, (0, 0), p)
    elif op == "occlusion":
        # rectangular soil-coloured blocks laid on a 6 x 5 grid until ~p% is covered
        h, w = img.shape[:2]
        gh, gw = h // 6, w // 5
        cells = [(i, j) for i in range(6) for j in range(5)]
        rng.shuffle(cells)
        n_cells = int(round(p / 100.0 * len(cells)))
        soil = np.array([96, 70, 48], dtype=np.float32) + rng.normal(0, 8, 3)
        out = img.copy()
        for (i, j) in cells[:n_cells]:
            out[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw] = np.clip(soil, 0, 255).astype(np.uint8)
        return out
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ ground truth and metrics
def gt_instances(ann):
    """connected components of the vegetation annotation with area >= MIN_AREA"""
    n, lab = cv2.connectedComponents((ann > 0).astype(np.uint8), connectivity=8)
    inst = []
    for k in range(1, n + 1):
        m = lab == k
        if int(m.sum()) >= MIN_AREA:
            inst.append(m)
    return inst


def score(pred_masks, pred_conf, gt):
    """pred_masks: list of bool arrays (full resolution)."""
    n_gt, n_pred = len(gt), len(pred_masks)
    if n_gt == 0:
        return None
    inter = np.zeros((n_pred, n_gt), dtype=np.float64)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt):
            u = np.logical_and(pm, gm).sum()
            if u:
                inter[i, j] = u
    iou = np.zeros_like(inter)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt):
            u = inter[i, j]
            if u:
                iou[i, j] = u / float(np.logical_or(pm, gm).sum())
    used_p, used_g = set(), set()
    for _ in range(min(n_pred, n_gt)):
        i, j = np.unravel_index(int(np.argmax(iou)), iou.shape)
        if iou[i, j] < 0.5:
            break
        used_p.add(int(i)); used_g.add(int(j)); iou[i, j] = -1
    tp = len(used_p)
    fn = n_gt - tp
    fp = n_pred - tp
    # loose detection: plant covered >= 20% by ANY predicted mask
    if n_pred:
        cover = np.array([[inter[i, j] / float(gm.sum()) for j, gm in enumerate(gt)] for i in range(n_pred)])
        loose_miss = int(np.sum(cover.max(axis=0) < 0.20))
    else:
        loose_miss = n_gt
    # false alarm: prediction whose overlap with ALL annotated vegetation is < 20% of its own area
    # (a plant split into several predicted pieces is NOT a false alarm)
    if n_pred:
        G = np.zeros(gt[0].shape, dtype=bool)
        for gm in gt:
            G |= gm
        fa_list = []
        for pm in pred_masks:
            ov = float(np.logical_and(pm, G).sum()) / float(pm.sum())
            fa_list.append(ov < 0.20)
        fa = float(np.mean(fa_list))
    else:
        fa = 0.0
    P = np.zeros(gt[0].shape, dtype=bool)
    for pm in pred_masks:
        P |= pm
    G = np.zeros(gt[0].shape, dtype=bool)
    for gm in gt:
        G |= gm
    union = float(np.logical_or(P, G).sum())
    return dict(iou=float(np.logical_and(P, G).sum()) / union if union else 0.0,
                miss=fn / n_gt, loose_miss=loose_miss / n_gt,
                false_alarm=fa,
                mean_conf=float(np.mean(pred_conf)) if pred_conf else 0.0, n_gt=n_gt, n_pred=n_pred,
                strict_fp=(fp / n_pred) if n_pred else 0.0)


# ------------------------------------------------------------------ helpers
def masks_full_res(r, shape):
    """Instance masks of one prediction, at ORIGINAL image resolution.
    r.masks.data lives in the letterboxed network input; r.masks.xy holds polygons in
    original-image coordinates, which is what the annotation masks use."""
    h, w = shape
    out = []
    if r.masks is None:
        return out
    for poly in r.masks.xy:
        m = np.zeros((h, w), dtype=np.uint8)
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        if int(m.sum()) > 0:
            out.append(m.astype(bool))
    return out


def _add_module_path(weights):
    """The paper's improved model pickles a reference to its custom attention module
    (coordatt.py). Walk up from the weights file to the folder that holds it."""
    d = os.path.abspath(os.path.dirname(weights))
    for _ in range(8):
        if os.path.isfile(os.path.join(d, "coordatt.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            return d
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", action="append", required=True, help="best.pt (repeatable; first = main model)")
    ap.add_argument("--data", required=True, help="CWFID root: images/, annotations/, train_test_split.yaml")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tag", action="append", default=None, help="model tag matching --weights order")
    a = ap.parse_args()

    from ultralytics import YOLO
    idir, adir = os.path.join(a.data, "images"), os.path.join(a.data, "annotations")
    split = yaml.safe_load(open(os.path.join(a.data, "train_test_split.yaml"), encoding="utf-8"))
    test_ids = {int(v) for v in split["test"]}
    files = sorted(f for f in os.listdir(idir) if f.endswith(".png"))
    items = []
    for f in files:
        sid = int(f.split("_")[0])
        img = cv2.cvtColor(cv2.imread(os.path.join(idir, f)), cv2.COLOR_BGR2RGB)
        ann = cv2.imread(os.path.join(adir, "%03d_annotation.png" % sid), cv2.IMREAD_GRAYSCALE)
        items.append(dict(sid=sid, split="test" if sid in test_ids else "train", img=img, gt=gt_instances(ann)))
    print("images: %d (test %d, train %d); GT plants: %d" % (
        len(items), sum(i["split"] == "test" for i in items), sum(i["split"] == "train" for i in items),
        sum(len(i["gt"]) for i in items)), flush=True)

    rows = []
    for mi, w in enumerate(a.weights):
        tag = (a.tag[mi] if a.tag and mi < len(a.tag) else os.path.basename(os.path.dirname(os.path.dirname(w))))
        _add_module_path(w)
        model = YOLO(w)
        t0 = time.time()
        acc = {}
        for it in items:
            for op in ["clean"] + list(OPERATORS):
                for lv in range(0, 5):
                    if op == "clean" and lv > 0:
                        continue
                    rng = np.random.default_rng([it["sid"], 20261201, lv])
                    im = it["img"] if op == "clean" else degrade(it["img"], op, lv, rng)
                    r = model.predict(im, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
                    pm = masks_full_res(r, im.shape[:2])
                    pc = r.boxes.conf.detach().cpu().numpy().tolist() if r.boxes is not None else []
                    s = score(pm, pc, it["gt"])
                    if s is None:
                        continue
                    key = (op, lv, it["split"])
                    acc.setdefault(key, []).append(s)
        print("  %s: done in %.0f s" % (tag, time.time() - t0), flush=True)
        for (op, lv, sp), ss in sorted(acc.items(), key=lambda kv: (kv[0][0] != "clean", kv[0][0], kv[0][1], kv[0][2])):
            def agg(k):
                v = np.array([s[k] for s in ss]); return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
            iou_m, iou_s = agg("iou"); miss_m, miss_s = agg("miss"); loose_m, loose_s = agg("loose_miss")
            fa_m, fa_s = agg("false_alarm"); cf_m, cf_s = agg("mean_conf")
            rows.append(dict(model=tag, split=sp, operator=op, level=lv,
                             param=(OPERATORS[op][1][lv - 1] if op != "clean" and lv > 0 else (1.0 if op == "clean" else 0.0)),
                             param_unit=("clean" if op == "clean" else OPERATORS[op][0]),
                             iou=iou_m, iou_sd=iou_s, miss_rate=miss_m, miss_rate_sd=miss_s,
                             loose_miss_rate=loose_m, loose_miss_rate_sd=loose_s,
                             false_alarm=fa_m, false_alarm_sd=fa_s, mean_conf=cf_m, mean_conf_sd=cf_s,
                             rel_loss=0.0, n_images=len(ss)))
    out_csv = os.path.join(HERE, "calibration_curves.csv")
    # relative IoU loss = 1 - IoU(level) / IoU(clean), per model and split
    for sp_ in ("test", "train"):
        for tg in {r["model"] for r in rows}:
            cl = [r for r in rows if r["model"] == tg and r["split"] == sp_ and r["operator"] == "clean"]
            if not cl:
                continue
            for r in rows:
                if r["model"] == tg and r["split"] == sp_:
                    r["rel_loss"] = 1.0 - r["iou"] / cl[0]["iou"] if cl[0]["iou"] > 0 else float("nan")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
    print("wrote", out_csv)

    # ---- curves -> degree map (main model; official test split if available) ----
    main_tag = (a.tag[0] if a.tag else rows[0]["model"])
    sp = "test" if any(r["model"] == main_tag and r["split"] == "test" for r in rows) else "train"
    sub = [r for r in rows if r["model"] == main_tag and r["split"] == sp]
    clean = next(r for r in sub if r["operator"] == "clean")
    cmap = {"_clean": dict(iou=clean["iou"], miss_rate=clean["miss_rate"], loose_miss_rate=clean["loose_miss_rate"],
                           false_alarm=clean["false_alarm"], split=sp, model=main_tag,
                           note="absolute rates of the recognition model on clean test images")}
    per_op = {}
    for op in OPERATORS:
        cs = sorted([r for r in sub if r["operator"] == op], key=lambda r: r["level"])
        xs = [0.0] + [float(r["param"]) for r in cs]
        rel = [0.0] + [max(0.0, r["rel_loss"]) for r in cs]
        per_op[op] = dict(xs=xs, rel=rel, rows=[clean] + cs,
                          max_reachable=float(np.max(rel)))
    for d in DEGREES:
        hit = {}
        for op, P in per_op.items():
            x = interp_x(P["xs"], P["rel"], d / 100.0)       # nan if this operator never causes a loss of d
            if x != x:
                continue
            rows_ = P["rows"]
            hit[op] = dict(param=float(x), param_unit=OPERATORS[op][0],
                           miss_rate=interp_y(P["xs"], [r["miss_rate"] for r in rows_], x),
                           loose_miss_rate=interp_y(P["xs"], [r["loose_miss_rate"] for r in rows_], x),
                           false_alarm=interp_y(P["xs"], [r["false_alarm"] for r in rows_], x))
        entry = dict(operators=hit, n_operators=len(hit),
                     max_reachable_loss={op: round(P["max_reachable"], 3) for op, P in per_op.items()})
        if hit:
            m = float(np.mean([v["miss_rate"] for v in hit.values()]))
            lm = float(np.mean([v["loose_miss_rate"] for v in hit.values()]))
            fa = float(np.mean([v["false_alarm"] for v in hit.values()]))
            entry["strict_miss_rate"] = m; entry["loose_miss_rate"] = lm; entry["false_alarm"] = fa
        cmap[str(d)] = entry
    # -> simulator rates. Absolute measured rates at each degree (the d = 0 condition of the
    # coordination benchmark is the ideal "reliable information" premise of LP-PFG).
    #   invisible fraction -> per-round loss probability of a 2-state Markov chain with re-detection Q_DET
    #   false-alarm rate     -> phantom arrival rate = (fa / (1 - fa)) * 0.25 per second, capped at 0.3
    combined = {}
    prev_q, prev_l = 0.0, 0.0
    for d in sorted(int(k) for k in cmap if k.isdigit()):
        e = cmap[str(d)]
        if "loose_miss_rate" not in e:
            continue
        m_cap = min(e["loose_miss_rate"], 0.80)
        q = min(0.95, m_cap * Q_DET / (1.0 - m_cap))
        fa = min(e["false_alarm"], 0.90)
        lam = min(0.30, fa / (1.0 - fa) * 0.25)
        q, lam = max(q, prev_q), max(lam, prev_l)         # monotone in d
        prev_q, prev_l = q, lam
        e["combined"] = dict(invisible_fraction=m_cap, q_miss_equivalent=q,
                            false_to_true_ratio=fa / (1.0 - fa), lam_ph_equivalent=lam)
        combined[str(d)] = dict(miss_rate=q, false_alarm=lam)
    cmap["combined"] = combined
    out_json = os.path.join(HERE, "calibration_map.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(dict(model=main_tag, data=os.path.abspath(a.data), imgsz=a.imgsz, conf=a.conf,
                       split=sp, degrees=list(DEGREES), q_det=Q_DET,
                       note="map.combined feeds run_all.py (sim.set_combined_map): miss_rate -> q_miss, false_alarm -> lam_ph",
                       map=cmap), f, indent=2, ensure_ascii=False)
    print("wrote", out_json)
    # ---- figure (x = intensity level, since operators have different units)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for op in OPERATORS:
            cs = [clean] + sorted([r for r in sub if r["operator"] == op], key=lambda r: r["level"])
            x = list(range(len(cs)))
            for ax, k in zip(axes, ["iou", "miss_rate", "false_alarm"]):
                ax.errorbar(x, [r[k] for r in cs], yerr=[r[k + "_sd"] for r in cs], marker="o", capsize=2, label=op)
                ax.set_xlabel("degradation intensity (0 = clean, 4 = strongest)"); ax.set_ylabel(k)
        axes[0].legend(fontsize=7); fig.suptitle("Perception degradation curves (%s, %s split)" % (main_tag, sp))
        fig.tight_layout(); fig.savefig(os.path.join(HERE, "calibration_curves.png"), dpi=150); plt.close(fig)
        print("wrote calibration_curves.png")
    except Exception as e:
        print("figure skipped:", repr(e))


def interp_x(xs, ys, target):
    """x at which the (monotone-enforced) curve y(x) reaches target; nan if it never does."""
    ys2 = np.maximum.accumulate(np.array(ys, dtype=float))
    if ys2[-1] < target:
        return float("nan")
    k = int(np.searchsorted(ys2, target))
    if k == 0:
        return float(xs[0])
    y0, y1 = ys2[k - 1], ys2[k]
    x0, x1 = xs[k - 1], xs[k]
    if y1 == y0:
        return float(x1)
    return float(x0 + (target - y0) / (y1 - y0) * (x1 - x0))


def interp_y(xs, ys, x):
    xs, ys = np.array(xs, dtype=float), np.array(ys, dtype=float)
    order = np.argsort(xs); xs, ys = xs[order], ys[order]
    return float(np.interp(x, xs, ys))


if __name__ == "__main__":
    sys.exit(main())
