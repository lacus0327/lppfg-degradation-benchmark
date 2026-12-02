# LP-PFG Perception-Degradation Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24745467.svg)](https://doi.org/10.5281/zenodo.24745467)

Data and code for the paper:

> **Perception Degradation and Equilibrium Bias in Potential-Game-Based Coordination of Heterogeneous Air–Ground Robots: A Controlled Benchmark Study**
> Qian Li, Chunlong Yue, Junyi Zhang, Kaikai Zhou, Bo Peng
> *Submitted to Applied Sciences*, December 2026 (under review).

## What this is

A controlled benchmark that measures how five types of perception degradation
(position error, observation latency, heading-estimation error, missed detection,
false detection) propagate into **LP-PFG**, a potential-game coordination rule for
heterogeneous air–ground agricultural robot teams. The degradation rates are
calibrated on the measured degradation curves of the authors' own field
crop/weed segmentation model. The framework under test is used **unmodified**;
the benchmark changes only the information its decision rule reads.

Main results (8,580 simulated episodes, 30 paired seeds per condition):

- Decision-layer error (potential gap, realised regret) grows by more than an
  order of magnitude with degradation, long before mission performance changes.
- The effect is strongly **asymmetric**: false detections reduce mission
  completion from 0.05 s⁻¹; missed detections up to 0.5 per-round loss
  probability leave completion at 1.000.
- Mission completion falls significantly only when task load, packet loss and
  degradation are all high (8 tasks, 30% packet loss, d ≥ 60%).
- At 50 robots, degradation appears as chattering and energy
  (nine times more role switches, +130% energy), which a simple tabulated
  reference strategy halves.

## Repository layout

| Path | Content |
|---|---|
| `coop/` | Benchmark code: verbatim copy of the LP-PFG specimen (`lppfg_core.py`), observation layer and degradation runner (`sim.py`), pure-NumPy statistics (`stats.py`), experiment driver (`run_all.py`), analysis and figure generation (`analyze.py`), regression tests (`regression_test.py`, `diff_core.py`), failure diagnostic (`diagnose_fault.py`) |
| `perception/` | Calibration script (`calibrate_degradation.py`) and its outputs: `calibration_curves.csv`, `calibration_map.json`, `calibration_curves.png` |
| `results/` | All raw episode records (`raw.csv`, one row per episode, 8,580 rows), machine-readable summary (`SUMMARY.md`), human-readable findings (`KEY_FINDINGS.md`), figures (300 dpi) |
| `submission_figs/` | Manuscript figures: framework schematic, calibration curves, single-type sweeps |
| `spot_check.py` | Independent check: reads `raw.csv` without any analysis code and verifies six key numbers |
| `TERMINOLOGY.md` | Terminology table (standard terms vs. paper-specific definitions) |
| `README_zh.md` | 中文说明 |

## Quick start

```bash
pip install -r requirements.txt        # numpy, matplotlib, pandas-free

python spot_check.py                   # verify the raw data (1 second)
python coop/analyze.py                 # regenerate SUMMARY.md and all figures
```

### Reproduce everything from scratch

```bash
python coop/regression_test.py         # specimen fidelity (90/90 rows reproduced)
python coop/run_all.py --workers 7     # all 8,580 episodes, resumable
python coop/analyze.py
```

Windows one-shot driver: `run_all.bat` (regression test → coordination
experiments → summary; every step is resumable).

### Re-run the perception calibration

`perception/run_perception.bat` re-runs the calibration against the CWFID
images. It requires the crop/weed segmentation model weights from the authors'
companion paper (currently under review); the calibration **outputs** used by
the benchmark (`calibration_curves.csv`, `calibration_map.json`) are already in
this repository. Contact the corresponding author for the weights.

## Data dictionary (`results/raw.csv`, one row per episode)

| Column | Meaning |
|---|---|
| `part` | Experiment part: A (single-type sweeps), B (combined degradation), B2 (failure), C (50-robot scale) |
| `channel` | Degradation type: none, noise, delay, velbias, phantom (false detection), miss |
| `level` | Level index within the sweep (0 = clean/baseline) |
| `value` | Physical value of the swept parameter at that level |
| `degree` | Combined degradation degree d in percent (0–80) |
| `n_tasks` | Number of moving task regions (3/5/8) |
| `seed` | Paired seed: the same seed generates the same world across all conditions |
| `group` | blind (degradation-blind) or reference (degradation-aware reference strategy) |
| `loss` | Packet loss probability (0–0.3) |
| `fault` | Whether one robot is lost mid-episode (B2) |
| `n_uav`, `n_ugv` | Team composition |
| `completion` | Fraction of tasks completed |
| `u_score`, `makespan`, `energy`, `switches` | Mission-layer measures (u_score unused in the paper) |
| `msgs` | Messages transmitted (bytes) |
| `min_dist`, `collision` | Minimum inter-robot distance; collision flag (distance < 2 m) |
| `mttr` | Time to restore coverage after the failure (B2) |
| `phi_gap` | Decision-layer measure: believed team cost minus true team cost |
| `regret_mean`, `regret_max` | Realised regret under true information (mean / max over robots) |
| `phantoms` | Number of false tasks generated |

## Design guarantees

- **Paired seeds**: the same seed generates the same initial world (task
  positions, robot positions, target motion); all degradation randomness comes
  from an independent stream — any two conditions with the same seed are
  directly paired for statistics.
- **Pre-registered criteria**: two-sided Wilcoxon signed-rank p < 0.05 and
  paired Cliff's |δ| ≥ 0.3, fixed before the data were examined.
- **Specimen fidelity**: the copied LP-PFG reproduces the original study's
  published results row by row (90/90), and with all degradation off the
  observation layer is inert (80/80 episode statistics identical).

## License and citation

Archived at Zenodo: https://doi.org/10.5281/zenodo.24745467 (concept DOI).

Data and text are released under [CC BY 4.0](LICENSE). The code in `coop/` and
`perception/` may be reused under MIT terms.

If you use this benchmark, please cite the paper (above) and this repository.

Funded by the Natural Science Foundation of Henan Province (262300422542) and
the Science and Technology Research Project of Henan Province (252102110374).
