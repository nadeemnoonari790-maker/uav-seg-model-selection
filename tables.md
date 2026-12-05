Table 2. Evaluated architectures and computational cost (256 × 256 input; throughput on one NVIDIA T4 at batch size 1, mean of the three measurements made in the three experiment runs).
| Model | Type | Params (M) | GMACs | fp32 (img/s) | fp16 (img/s) |
|---|---|---|---|---|---|
| U-Net (R34) | CNN | 24.4 | 7.91 | 82 | 139 |
| U-Net (R50) | CNN | 32.5 | 10.75 | 62 | 114 |
| UNet++ (R34) | CNN | 26.1 | 18.50 | 39 | 97 |
| FPN (R50) | CNN | 26.1 | 7.84 | 110 | 113 |
| PSPNet (R50) | CNN | 24.3 | 2.98 | 231 | 236 |
| DeepLabV3+ (R50) | CNN | 26.7 | 9.19 | 108 | 118 |
| DeepLabV3+ (R101) | CNN | 45.7 | 14.05 | 70 | 68 |
| MA-Net (R50) | CNN | 147.4 | 18.70 | 41 | 72 |
| SegFormer-B0 | Transformer | 3.7 | 1.72 | 107 | 88 |
| SegFormer-B2 | Transformer | 27.4 | 14.25 | 45 | 44 |

Table 3. Test mIoU (%) as mean ± SD over three seeds, with the rank on each dataset in parentheses. Bold: best per dataset.
| Model | SDD | Aeroscapes | UAVid | Mean rank |
|---|---|---|---|---|
| SegFormer-B2 | **87.84 ± 0.17 (1)** | **63.03 ± 0.30 (1)** | **63.21 ± 0.51 (1)** | 1.0 |
| DeepLabV3+ (R101) | 85.87 ± 0.33 (3) | 55.28 ± 0.61 (2) | 58.32 ± 0.27 (3) | 2.7 |
| U-Net (R50) | 86.11 ± 0.17 (2) | 41.27 ± 3.37 (8) | 58.59 ± 0.35 (2) | 4.0 |
| FPN (R50) | 85.44 ± 0.08 (6) | 55.25 ± 0.78 (3) | 58.31 ± 0.12 (4) | 4.3 |
| DeepLabV3+ (R50) | 85.76 ± 0.34 (4) | 54.35 ± 1.04 (4) | 57.69 ± 0.46 (6) | 4.7 |
| UNet++ (R34) | 85.75 ± 0.12 (5) | 42.66 ± 0.59 (7) | 58.09 ± 0.14 (5) | 5.7 |
| SegFormer-B0 | 85.31 ± 0.23 (7) | 49.20 ± 1.71 (5) | 56.75 ± 0.02 (8) | 6.7 |
| U-Net (R34) | 85.02 ± 0.15 (8) | 35.99 ± 2.03 (10) | 56.89 ± 0.50 (7) | 8.3 |
| PSPNet (R50) | 81.02 ± 0.10 (10) | 46.60 ± 1.72 (6) | 52.53 ± 0.11 (9) | 8.3 |
| MA-Net (R50) | 81.97 ± 4.49 (9) [2 runs] | 37.62 ± 4.30 (9) | 50.98 ± 9.08 (10) | 9.3 |
Note: MA-Net (R50) on SDD has two successful runs (seed 1 failed); its seed 2 run on SDD and Aeroscapes and its seeds 0 and 1 on UAVid collapsed during training (Section 4.1). Kendall's W across the three datasets = 0.78.

Table 4. Ranking uncertainty from the joint image-and-seed bootstrap (B = 2000).
| Dataset | Test images | Leader | P(best) of leader | Models tied with leader | Separable adjacent pairs | Leader margin over #2 [95% CI] |
|---|---|---|---|---|---|---|
| SDD | 60 | SegFormer-B2 | 1.00 | 0 | 3 of 9 | 1.73 [1.20, 2.31] |
| Aeroscapes | 648 | SegFormer-B2 | 1.00 | 0 | 8 of 9 | 7.75 [6.51, 9.18] |
| UAVid | 150 | SegFormer-B2 | 1.00 | 0 | 3 of 9 | 4.63 [3.87, 5.59] |

Table 5. Beyond-accuracy properties (seed means): expected calibration error (ECE, ×100), mean relative mIoU drop under ten corruptions (%), and flip rate under small geometric perturbations (%). Lower is better for all three.
| Model | ECE SDD | ECE Aero | ECE UAVid | Drop SDD | Drop Aero | Drop UAVid | Flip SDD | Flip Aero | Flip UAVid |
|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B2 | 1.28 | 2.76 | 5.44 | 8.0 | 7.4 | 9.1 | 1.70 | 3.18 | 4.24 |
| DeepLabV3+ (R101) | 1.24 | 3.76 | 5.97 | 22.5 | 21.8 | 24.5 | 2.17 | 4.56 | 5.65 |
| U-Net (R50) | 0.89 | 3.81 | 5.10 | 25.5 | 25.9 | 22.0 | 2.11 | 4.60 | 6.45 |
| FPN (R50) | 1.27 | 4.12 | 5.85 | 23.5 | 23.1 | 20.8 | 2.34 | 5.04 | 5.97 |
| DeepLabV3+ (R50) | 0.91 | 3.53 | 5.63 | 24.3 | 24.0 | 21.2 | 2.03 | 4.19 | 5.56 |
| UNet++ (R34) | 0.83 | 3.30 | 4.44 | 23.3 | 17.6 | 21.6 | 2.19 | 4.60 | 5.77 |
| SegFormer-B0 | 0.94 | 3.50 | 4.52 | 14.3 | 11.0 | 13.5 | 2.29 | 3.71 | 5.08 |
| U-Net (R34) | 0.72 | 3.69 | 4.46 | 22.7 | 14.3 | 20.9 | 2.22 | 4.86 | 5.87 |
| PSPNet (R50) | 0.54 | 3.02 | 2.69 | 32.9 | 36.1 | 31.6 | 2.71 | 4.94 | 7.33 |
| MA-Net (R50) | 1.05 | 2.40 | 2.16 | 26.9 | 25.8 | 23.0 | 2.18 | 5.47 | 6.93 |

Table 6. Leave-one-dataset-out selection under deployment constraints. For each held-out (deployment) dataset, the model chosen from the two source datasets by each rule and its selection regret (mIoU points).
| Constraint | Held-out dataset | Best admissible model (mIoU) | Mean z-score | Mean rank | Minimax | LCB | Random (expected) |
|---|---|---|---|---|---|---|---|
| None | SDD | SegFormer-B2 (87.84) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 2.83 |
| None | Aeroscapes | SegFormer-B2 (63.03) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 14.91 |
| None | UAVid | SegFormer-B2 (63.21) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 6.08 |
| ≥ 60 img/s | SDD | U-Net (R50) (86.11) | DeepLabV3+ (R101): 0.24 | DeepLabV3+ (R101): 0.24 | DeepLabV3+ (R101): 0.24 | DeepLabV3+ (R101): 0.24 | 1.42 |
| ≥ 60 img/s | Aeroscapes | DeepLabV3+ (R101) (55.28) | U-Net (R50): 14.02 | U-Net (R50): 14.02 | U-Net (R50): 14.02 | U-Net (R50): 14.02 | 8.81 |
| ≥ 60 img/s | UAVid | U-Net (R50) (58.59) | DeepLabV3+ (R101): 0.27 | DeepLabV3+ (R101): 0.27 | DeepLabV3+ (R101): 0.27 | DeepLabV3+ (R101): 0.27 | 2.13 |
| ≥ 100 img/s | SDD | U-Net (R50) (86.11) | FPN (R50): 0.67 | FPN (R50): 0.67 | FPN (R50): 0.67 | FPN (R50): 0.67 | 1.44 |
| ≥ 100 img/s | Aeroscapes | FPN (R50) (55.25) | U-Net (R50): 13.98 | U-Net (R50): 13.98 | U-Net (R50): 13.98 | U-Net (R50): 13.98 | 8.56 |
| ≥ 100 img/s | UAVid | U-Net (R50) (58.59) | DeepLabV3+ (R50): 0.90 | FPN (R50): 0.27 | FPN (R50): 0.27 | DeepLabV3+ (R50): 0.90 | 1.78 |
| ≤ 30 M params | SDD | SegFormer-B2 (87.84) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 2.68 |
| ≤ 30 M params | Aeroscapes | SegFormer-B2 (63.03) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 13.45 |
| ≤ 30 M params | UAVid | SegFormer-B2 (63.21) | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | SegFormer-B2: 0.00 | 5.57 |

Table 7. Do source-dataset signals predict the held-out ranking? Spearman correlation between the ranking given by each signal on the two source datasets (averaged) and the mIoU ranking on the held-out dataset, mean over the three folds, and the regret of selecting the top model by that signal (unconstrained).
| Signal used for ranking | Spearman ρ (mean) | ρ per fold (SDD / Aero / UAVid held out) | Regret, mean (mIoU pts) |
|---|---|---|---|
| mIoU | 0.68 | 0.75 / 0.53 / 0.76 | 0.00 |
| mDice | 0.68 | 0.68 / 0.61 / 0.76 | 0.00 |
| ECE | -0.66 | -0.44 / -0.77 / -0.76 | 11.00 |
| Robustness drop | 0.36 | 0.35 / 0.35 / 0.39 | 0.00 |
| Flip rate | 0.56 | 0.62 / 0.55 / 0.52 | 0.00 |
| Boundary accuracy | 0.62 | 0.84 / 0.20 / 0.81 | 0.00 |
| Seed SD | 0.38 | 0.55 / 0.03 / 0.56 | 2.59 |
| Composite: mIoU only | 0.68 | – | 0.00 |
| Composite: mIoU + calibration | 0.02 | – | 6.79 |
| Composite: mIoU + robustness + stability | 0.56 | – | 0.00 |
| Composite: mIoU + seed stability | 0.64 | – | 0.00 |
| Composite: mIoU + all reliability signals | 0.40 | – | 0.00 |
Note: ECE, robustness drop, flip rate and seed SD are ranked so that lower values rank higher.

Table 8. Ablations computed from the 90 runs (no additional training).
| Ablation | Setting | Result |
|---|---|---|
| A1 seeds used for selection | 1 seed vs mean of the other 2 (9 splits) | in-domain regret 0.00 (max 0.00); top-1 agreement 1.00; mean Kendall τ 0.81 |
| A4 LCB confidence | 80% | mean leave-one-dataset-out regret 0.00 |
| A4 LCB confidence | 90% | mean leave-one-dataset-out regret 0.00 |
| A4 LCB confidence | 95% | mean leave-one-dataset-out regret 0.00 |
| A5 test-set size | SDD | max P(best) at 25%: 0.985, 50%: 0.995, 100%: 1.000 (leader always SegFormer-B2) |
| A5 test-set size | Aeroscapes | max P(best) at 25%: 1.000, 50%: 1.000, 100%: 1.000 (leader always SegFormer-B2) |
| A5 test-set size | UAVid | max P(best) at 25%: 1.000, 50%: 1.000, 100%: 1.000 (leader always SegFormer-B2) |
| A6 training budget | SDD | Kendall τ (val. ranking at epoch → final test ranking): 5: 0.64, 10: 0.78, 15: 0.91, 20: 0.82, 25: 0.87, 30: 0.87; top-1 correct at every budget |
| A6 training budget | Aeroscapes | Kendall τ (val. ranking at epoch → final test ranking): 5: 0.82, 10: 0.87, 15: 0.78, 20: 0.82, 25: 0.87, 30: 0.87; top-1 correct at every budget |
| A6 training budget | UAVid | Kendall τ (val. ranking at epoch → final test ranking): 5: 0.60, 10: 0.64, 15: 0.73, 20: 0.73, 25: 0.78, 30: 0.78; top-1 correct at every budget |
| A7 SEI design | SDD | distinct winners across 4 SEI variants — Balanced: 2; Accuracy: 1; Speed: 1; Lightweight: 3 |
| A7 SEI design | Aeroscapes | distinct winners across 4 SEI variants — Balanced: 2; Accuracy: 1; Speed: 1; Lightweight: 1 |
| A7 SEI design | UAVid | distinct winners across 4 SEI variants — Balanced: 1; Accuracy: 1; Speed: 1; Lightweight: 1 |
| A8 ranking metric | SDD | Kendall τ with mIoU ranking — mDice: 1.00; OA: 0.96; ECE: -0.38; Robustness drop: 0.33; Flip rate: 0.60; Boundary accuracy: 0.69 |
| A8 ranking metric | Aeroscapes | Kendall τ with mIoU ranking — mDice: 1.00; OA: 0.64; ECE: -0.11; Robustness drop: 0.24; Flip rate: 0.38; Boundary accuracy: 0.07 |
| A8 ranking metric | UAVid | Kendall τ with mIoU ranking — mDice: 0.87; OA: 0.82; ECE: -0.56; Robustness drop: 0.16; Flip rate: 0.24; Boundary accuracy: 0.64 |
