# Generates the manuscript tables (markdown) directly from the verified result files.
import json, numpy as np
import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
A = json.load(open(f'{D}/analysis.json')); BS = json.load(open(f'{D}/boot_summary.json'))
M = A['models']; DSS = A['datasets']; P = A['per_dataset']
NAME = {'unet_r34': 'U-Net (R34)', 'unet_r50': 'U-Net (R50)', 'unetpp_r34': 'UNet++ (R34)', 'fpn_r50': 'FPN (R50)', 'pspnet_r50': 'PSPNet (R50)',
        'dlv3p_r50': 'DeepLabV3+ (R50)', 'dlv3p_r101': 'DeepLabV3+ (R101)', 'manet_r50': 'MA-Net (R50)', 'segformer_b0': 'SegFormer-B0', 'segformer_b2': 'SegFormer-B2'}
DSN = {'sdd': 'SDD', 'aero': 'Aeroscapes', 'uavid': 'UAVid'}
C = {d: json.load(open(f'{D}/compact_{d}.json'))['cost'] for d in DSS}
out = []
f = lambda v, n=2: '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{n}f}'
# Table 2: models and cost (cost averaged over the three measurement runs)
out.append('Table 2. Evaluated architectures and computational cost (256 × 256 input; throughput on one NVIDIA T4 at batch size 1, mean of the three measurements made in the three experiment runs).')
out.append('| Model | Type | Params (M) | GMACs | fp32 (img/s) | fp16 (img/s) |'); out.append('|---|---|---|---|---|---|')
for m in M:
    c = np.array([C[d][m] for d in DSS]).mean(0)
    out.append(f"| {NAME[m]} | {'Transformer' if 'segformer' in m else 'CNN'} | {c[0]:.1f} | {c[1]:.2f} | {c[2]:.0f} | {c[3]:.0f} |")
out.append('')
# Table 3: mIoU mean ± SD, rank, per dataset + mean rank
out.append('Table 3. Test mIoU (%) as mean ± SD over three seeds, with the rank on each dataset in parentheses. Bold: best per dataset.')
out.append('| Model | SDD | Aeroscapes | UAVid | Mean rank |'); out.append('|---|---|---|---|---|')
rk = np.array([P[d]['rank'] for d in DSS], float)
order = np.argsort(rk.mean(0))
for i in order:
    cells = []
    for k, d in enumerate(DSS):
        s = f"{P[d]['mean'][i]:.2f} ± {P[d]['sd'][i]:.2f} ({int(rk[k, i])})"
        if P[d]['n_ok'][i] < 3: s += f" [{P[d]['n_ok'][i]} runs]"
        if int(rk[k, i]) == 1: s = '**' + s + '**'
        cells.append(s)
    out.append(f"| {NAME[M[i]]} | " + ' | '.join(cells) + f" | {rk[:, i].mean():.1f} |")
out.append("Note: MA-Net (R50) on SDD has two successful runs (seed 1 failed); its seed 2 run on SDD and Aeroscapes and its seeds 0 and 1 on UAVid collapsed during training (Section 4.1). Kendall's W across the three datasets = " + f"{A['cross']['kendall_W']:.2f}.")
out.append('')
# Table 4: bootstrap summary
out.append('Table 4. Ranking uncertainty from the joint image-and-seed bootstrap (B = 2000).')
out.append('| Dataset | Test images | Leader | P(best) of leader | Models tied with leader | Separable adjacent pairs | Leader margin over #2 [95% CI] |'); out.append('|---|---|---|---|---|---|---|')
for d in DSS:
    b = BS[d]; lead = max(b['pb'], key=b['pb'].get); a0 = b['adj'][0]
    out.append(f"| {DSN[d]} | {b['n']} | {NAME[lead]} | {b['pb'][lead]:.2f} | {len(b['tied'])} | {b['nsep']} of {len(b['adj'])} | {a0[2]:.2f} [{a0[3]:.2f}, {a0[4]:.2f}] |")
out.append('')
# Table 5: beyond-accuracy (ECE, robustness drop, flip rate), per dataset
out.append('Table 5. Beyond-accuracy properties (seed means): expected calibration error (ECE, ×100), mean relative mIoU drop under ten corruptions (%), and flip rate under small geometric perturbations (%). Lower is better for all three.')
out.append('| Model | ECE SDD | ECE Aero | ECE UAVid | Drop SDD | Drop Aero | Drop UAVid | Flip SDD | Flip Aero | Flip UAVid |'); out.append('|---|---|---|---|---|---|---|---|---|---|')
for i in order:
    e = [P[d]['ece'][i] * 100 for d in DSS]; dr = [P[d]['drop'][i] for d in DSS]; fl = [P[d]['flip'][i] for d in DSS]
    out.append(f"| {NAME[M[i]]} | " + ' | '.join(f(v) for v in e) + ' | ' + ' | '.join(f(v, 1) for v in dr) + ' | ' + ' | '.join(f(v) for v in fl) + ' |')
out.append('')
# Table 6: constrained selection, per held-out dataset
ND = A['N3_detail']
out.append('Table 6. Leave-one-dataset-out selection under deployment constraints. For each held-out (deployment) dataset, the model chosen from the two source datasets by each rule and its selection regret (mIoU points).')
out.append('| Constraint | Held-out dataset | Best admissible model (mIoU) | Mean z-score | Mean rank | Minimax | LCB | Random (expected) |'); out.append('|---|---|---|---|---|---|---|---|')
for cn, lab in [('none', 'None'), ('FPS>=60', '≥ 60 img/s'), ('FPS>=100', '≥ 100 img/s'), ('Params<=30M', '≤ 30 M params')]:
    for t in DSS:
        r = ND[cn][t]['rules']; g = lambda k: f"{NAME[r[k]['model']]}: {r[k]['regret']:.2f}"
        out.append(f"| {lab} | {DSN[t]} | {NAME[ND[cn][t]['target_best']]} ({ND[cn][t]['target_best_miou']:.2f}) | {g('pooled_z')} | {g('mean_rank')} | {g('minimax')} | {g('reliability_lcb')} | {r['random_expected']['regret']:.2f} |")
out.append('')
# Table 7: N1 transferability
T = A['N1_transferability']
out.append('Table 7. Do source-dataset signals predict the held-out ranking? Spearman correlation between the ranking given by each signal on the two source datasets (averaged) and the mIoU ranking on the held-out dataset, mean over the three folds, and the regret of selecting the top model by that signal (unconstrained).')
out.append('| Signal used for ranking | Spearman ρ (mean) | ρ per fold (SDD / Aero / UAVid held out) | Regret, mean (mIoU pts) |'); out.append('|---|---|---|---|')
for k, v in T['per_signal'].items():
    out.append(f"| {k} | {v['spearman_mean']:.2f} | {' / '.join(f'{x:.2f}' for x in v['spearman_folds'])} | {v['regret_mean']:.2f} |")
for k, v in T['composite'].items():
    out.append(f"| Composite: {k} | {v['spearman_mean']:.2f} | – | {v['regret_mean']:.2f} |")
out.append('Note: ECE, robustness drop, flip rate and seed SD are ranked so that lower values rank higher.')
out.append('')
# Table 8: ablations
AB = A['ablations']
out.append('Table 8. Ablations computed from the 90 runs (no additional training).')
out.append('| Ablation | Setting | Result |'); out.append('|---|---|---|')
v = AB['A1_seeds']['1']
out.append(f"| A1 seeds used for selection | 1 seed vs mean of the other 2 (9 splits) | in-domain regret {v['regret_mean']:.2f} (max {v['regret_max']:.2f}); top-1 agreement {v['top1_agree']:.2f}; mean Kendall τ {v['kendall_vs_heldout']:.2f} |")
for k, v in AB['A4_lcb_conf'].items():
    out.append(f"| A4 LCB confidence | {float(k):.0%} | mean leave-one-dataset-out regret {v['mean']:.2f} |")
for d in DSS:
    s = ', '.join(f"{int(float(k) * 100)}%: {BS[d]['A5'][k][1]:.3f}" for k in sorted(BS[d]['A5'], key=float))
    out.append(f"| A5 test-set size | {DSN[d]} | max P(best) at {s} (leader always {NAME[BS[d]['A5']['1.0'][2]]}) |")
for d in DSS:
    e = AB['A6_epochs'][d]; s = ', '.join(f"{k}: {e[k]['kendall']:.2f}" for k in sorted(e, key=int))
    out.append(f"| A6 training budget | {DSN[d]} | Kendall τ (val. ranking at epoch → final test ranking): {s}; top-1 correct at every budget |")
E = A['efficiency']
for d in DSS:
    a7 = E[d]['A7']; s = '; '.join(f"{sc}: {a7[sc]['n_distinct']}" for sc in a7)
    out.append(f"| A7 SEI design | {DSN[d]} | distinct winners across 4 SEI variants — {s} |")
for d in DSS:
    a8 = AB['A8_metric'][d]; s = '; '.join(f"{k.replace(' (lower better)', '')}: {v['kendall']:.2f}" for k, v in a8.items() if k != 'mIoU winner')
    out.append(f"| A8 ranking metric | {DSN[d]} | Kendall τ with mIoU ranking — {s} |")
open(os.path.join(D, '..', 'tables.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
