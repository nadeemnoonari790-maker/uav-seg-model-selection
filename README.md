# Reliability-Aware Model Selection for UAV Semantic Segmentation: code and results

This folder contains the code and all result files behind the manuscript. Every number in the paper is produced from the files in `results/` by the scripts in `code/`.

## Experiments
- 3 datasets (SDD, Aeroscapes, UAVid) × 10 models × 3 seeds = 90 training runs.
- Run on Kaggle, 2 × NVIDIA T4, with one protocol: 30 epochs, AdamW 1e-4, cosine schedule, batch 16, 256 × 256 tiles, mixed precision.
- Kaggle notebook versions: SDD = script version 378073330 (29/30 runs, 1 MA-Net run failed); Aeroscapes = 378073633 (30/30); UAVid = 378315633 (30/30). A first UAVid attempt failed at evaluation because the official test masks contain label 255 ("unrecognized colour"). These pixels are now ignored (see `cm_of` in `exp.py`), and UAVid was retrained from scratch with the same settings.

## Code (`code/`)
| File | Purpose |
|---|---|
| `exp.py` | Dataset preparation, training and full evaluation of one (dataset, model, seed) run: accuracy, ECE, boundary accuracy, robustness, flip rate and cost |
| `run_all.py` | Runs all 30 runs of one dataset on two GPUs, then the cost pass; writes `summary_<dataset>.json` |
| `boot.py` | Joint image-and-seed bootstrap (B = 2000) from the per-image confusion matrices: P(best), adjacent-pair CIs, ties, test-set-size ablation |
| `analysis_real.py` | All statistics in the paper: per-dataset summaries, Kendall W/τ, selection regret, LCB rule, constrained selection, signal transferability, ablations, efficiency/SEI |
| `report_real.py`, `extra_figs.py` | All manuscript figures (600 dpi) from the result files |
| `make_tables.py` | Manuscript tables from the result files |
| `build_docx.js` | Builds the manuscript .docx from markdown |

Usage:
- Training and evaluation (designed for a Kaggle notebook with the three datasets attached as inputs): `python exp.py --dataset sdd --models segformer_b2 --seeds 0` for a single run, or `python run_all.py uavid` for all 30 runs of one dataset.
- Bootstrap: `python boot.py <dir with *_cms.npy files> boot.json`.
- Reproduce every statistic, figure and table from the included results (CPU only, a few minutes):
  ```
  cd code
  python analysis_real.py      # writes results/analysis.json
  python report_real.py        # figures
  python extra_figs.py         # remaining figures
  python make_tables.py        # tables.md (all manuscript tables)
  ```
  Running these from a clean copy reproduces `results/analysis.json` byte-for-byte and the manuscript tables exactly.
Requirements: PyTorch, segmentation-models-pytorch 0.3.4, transformers, fvcore, numpy, scipy, matplotlib.

## Results (`results/`)
| File | Content |
|---|---|
| `compact_<dataset>.json` | Every run, as `[model, seed, mIoU, per-class IoU, mDice, OA, ECE, boundary acc., interior acc., Moran's I, robustness drop %, flip rate, best val mIoU, val curve (30 epochs), train seconds, per-corruption mIoU, per-perturbation flip rate]`, plus cost `[params M, GMACs, fps fp32, fps fp16]` per model. These are rounded copies of Kaggle's `summary_<dataset>.json`, verified by length and checksum after transfer. |
| `boot_summary.json` | Bootstrap summary for each dataset: P(best), ties, adjacent-pair differences with 95% CIs, test-set-size ablation (verified by checksum against the Kaggle output) |
| `analysis.json` | Output of `analysis_real.py` |
| `regret_sweep.json` | Selection regret for every throughput floor from 0 to 240 images/s (Fig. 8) |

## Licence
- Code (`code/`): MIT licence, see `LICENSE`.
- Results and figures (`results/`, `figures/`): CC BY 4.0, see `LICENSE-DATA.md`.
- Please cite using `CITATION.cff`.

## Figures
`figA`–`figF` and `fig2`, `fig4`, `fig5`, `fig6` are the ten manuscript figures. `fig3_rank_matrix.png` is supplementary (its content is in Table 3).

## Notes
- Failed or collapsed runs are reported, not removed or re-run. MA-Net (R50) failed in 5 of 9 runs, most likely from numerical instability in fp16 training; this was not confirmed with fp32 runs.
- The trained model weights were not kept, to stay within Kaggle's output limits.
- Datasets are not included; download them from their original providers (SDD: TU Graz Institute of Computer Graphics and Vision; Aeroscapes; UAVid).
