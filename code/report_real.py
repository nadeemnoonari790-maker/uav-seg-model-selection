# Figures (300 dpi PNG) and table data for the manuscript, generated only from analysis.json (real results).
# Usage: python report_real.py [results_dir]
import json, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
A = json.load(open(f'{D}/analysis.json')); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'); os.makedirs(FIG, exist_ok=True)
DSS = A['datasets']; M = A['models']; P = A['per_dataset']
NAME = {'unet_r34': 'U-Net (R34)', 'unet_r50': 'U-Net (R50)', 'unetpp_r34': 'U-Net++ (R34)', 'fpn_r50': 'FPN (R50)', 'pspnet_r50': 'PSPNet (R50)',
        'dlv3p_r50': 'DeepLabV3+ (R50)', 'dlv3p_r101': 'DeepLabV3+ (R101)', 'manet_r50': 'MA-Net (R50)', 'segformer_b0': 'SegFormer-B0', 'segformer_b2': 'SegFormer-B2'}
DSN = {'sdd': 'SDD', 'aero': 'Aeroscapes', 'uavid': 'UAVid'}
COL = {'sdd': '#1b6ca8', 'aero': '#d1495b', 'uavid': '#2a9d8f'}
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False})
arr = lambda x: np.array([np.nan if v is None else v for v in x], float)
T = {}

# Fig 2: seed spread per dataset (every run shown, failed runs marked)
fig, axs = plt.subplots(1, len(DSS), figsize=(2.45 * len(DSS), 3.0), sharey=False)
axs = np.atleast_1d(axs)
for ax, d in zip(axs, DSS):
    mean = arr(P[d]['mean']); o = np.argsort(np.nan_to_num(mean, nan=-1))
    runs = json.load(open(f'{D}/compact_{d}.json'))['runs']; X = {(r[0], r[1]): r[2] * 100 for r in runs}
    for y, i in enumerate(o):
        vals = [X.get((M[i], s)) for s in (0, 1, 2)]
        ok = [v for v in vals if v is not None]
        ax.plot(ok, [y] * len(ok), 'o', ms=3, mfc='white', mec=COL[d], mew=.8)
        ax.plot(np.mean(ok), y, '|', ms=9, color='k', mew=1.2)
        if len(ok) < 3: ax.text(min(ok) - .3, y, '×' * (3 - len(ok)), color='#999', ha='right', va='center', fontsize=7)
    ax.set_yticks(range(len(M))); ax.set_yticklabels([NAME[M[i]] for i in o]); ax.set_title(DSN[d], fontsize=9); ax.set_xlabel('Test mIoU (%)')
    ax.grid(axis='x', lw=.3, alpha=.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig2_seed_spread.png', dpi=600); plt.close()

# Fig 3: rank matrix across datasets
if len(DSS) > 1:
    Mean = np.array([arr(P[d]['mean']) for d in DSS]).T; Rk = np.array([P[d]['rank'] for d in DSS], float).T
    o = np.argsort(Rk.mean(1))
    fig, ax = plt.subplots(figsize=(1.2 + 1.0 * len(DSS), 3.4))
    im = ax.imshow(Rk[o], cmap='viridis_r', vmin=1, vmax=len(M), aspect='auto')
    for r, i in enumerate(o):
        for c in range(len(DSS)):
            ax.text(c, r, f'{Mean[i, c]:.1f}\n#{int(Rk[i, c])}', ha='center', va='center', fontsize=6.3, color='k' if Rk[i, c] <= 4 else 'w')
    ax.set_xticks(range(len(DSS))); ax.set_xticklabels([DSN[d] for d in DSS]); ax.set_yticks(range(len(M))); ax.set_yticklabels([NAME[M[i]] for i in o])
    ax.set_title(f"Kendall's W = {A['cross']['kendall_W']:.2f}", fontsize=9)
    cb = fig.colorbar(im, fraction=.05, pad=.03); cb.set_label('Rank (1 = best)')
    fig.tight_layout(); fig.savefig(f'{FIG}/fig3_rank_matrix.png', dpi=600); plt.close()

# Fig 4: efficiency (accuracy vs fp16 throughput), Pareto/selectable marked
E = A['efficiency']
ABBR = {'unet_r34': 'U34', 'unet_r50': 'U50', 'unetpp_r34': 'U++', 'fpn_r50': 'FPN', 'pspnet_r50': 'PSP', 'dlv3p_r50': 'DL50',
        'dlv3p_r101': 'DL101', 'manet_r50': 'MA', 'segformer_b0': 'SF-B0', 'segformer_b2': 'SF-B2'}
from matplotlib.lines import Line2D
fig, axs = plt.subplots(1, len(DSS), figsize=(2.55 * len(DSS), 2.7)); axs = np.atleast_1d(axs)
for ax, d in zip(axs, DSS):
    e = E[d]; f = arr(e['fps_fp16']); mi = arr(P[d]['mean']); sz = arr(e['params_M'])
    for i in range(len(M)):
        mk = 'D' if e['selectable'][i] else 'o'; fc = COL[d] if e['pareto'][i] else 'white'
        ax.scatter(f[i], mi[i], s=14 + sz[i] * .6, marker=mk, facecolor=fc, edgecolor=COL[d], lw=.8, zorder=3)
    order = np.argsort(mi); placed = []
    for i in order:
        yt = mi[i]; xt = f[i]
        for (px, py) in placed:
            if abs(px - xt) < 48 and abs(py - yt) < (np.nanmax(mi) - np.nanmin(mi)) * .075: yt = py + (np.nanmax(mi) - np.nanmin(mi)) * .075
        placed.append((xt, yt)); ax.annotate(ABBR[M[i]], (f[i], mi[i]), xytext=(xt + 6, yt), textcoords='data', fontsize=6, va='center',
                                             arrowprops=dict(arrowstyle='-', lw=.3, color='#999') if abs(yt - mi[i]) > 1e-6 else None)
    ax.axvline(60, ls='--', lw=.6, color='#888'); ax.text(56, (np.nanmax(mi) + np.nanmin(mi)) / 2, '60 images/s', fontsize=6, color='#666', rotation=90, ha='right', va='center')
    ax.set_xlim(30, 270); ax.set_xlabel('Throughput, T4 fp16 (images/s)'); ax.set_ylabel('mIoU (%)'); ax.set_title(DSN[d], fontsize=9)
h = [Line2D([], [], marker='D', ls='', mfc='#555', mec='#555', label='Pareto, selectable by SEI'), Line2D([], [], marker='o', ls='', mfc='#555', mec='#555', label='Pareto only'),
     Line2D([], [], marker='o', ls='', mfc='white', mec='#555', label='Dominated')]
fig.legend(handles=h, loc='lower center', ncol=3, fontsize=6.5, bbox_to_anchor=(.5, -.01)); fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(f'{FIG}/fig4_efficiency.png', dpi=600); plt.close()

# Fig 5: selection regret on each held-out dataset, by rule and deployment constraint
if 'N3_detail' in A:
    ND = A['N3_detail']; cons = ['none', 'FPS>=60', 'FPS>=100']
    rules = [('single', 'One source dataset (avg.)', '#cfcfcf'), ('pooled_z', 'Two sources, mean z-score', '#9a9a9a'), ('mean_rank', 'Two sources, mean rank', '#6f6f6f'),
             ('minimax', 'Two sources, minimax', '#3d3d3d'), ('reliability_lcb', 'Two sources, LCB', '#1b6ca8'), ('random_expected', 'Random choice (expected)', 'white')]
    fig, axs = plt.subplots(1, len(cons), figsize=(7.2, 2.6), sharey=True)
    w = .13; x = np.arange(len(DSS))
    for ax, c in zip(axs, cons):
        for j, (k, l, col) in enumerate(rules):
            v = []
            for t in DSS:
                R = ND[c][t]['rules']
                v.append(np.mean([R[q]['regret'] for q in R if q.startswith('source_')]) if k == 'single' else R[k]['regret'])
            ax.bar(x + (j - 2.5) * w, v, w, color=col, edgecolor='k', lw=.4, label=l, hatch='//' if k == 'random_expected' else None)
        ax.set_xticks(x); ax.set_xticklabels([DSN[t] for t in DSS]); ax.set_xlabel('Held-out (deployment) dataset')
        ax.set_title({'none': 'No constraint', 'FPS>=60': 'Throughput ≥ 60 images/s', 'FPS>=100': 'Throughput ≥ 100 images/s'}[c], fontsize=8)
        ax.grid(axis='y', lw=.3, alpha=.5)
    axs[0].set_ylabel('Selection regret (mIoU points)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.5, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(f'{FIG}/fig5_regret.png', dpi=600); plt.close()

# Fig 6: metric agreement (A8) and training-budget agreement (A6)
AB = A['ablations']
ks = [k for k in AB['A8_metric'][DSS[0]] if k != 'mIoU winner']
K = np.array([[AB['A8_metric'][d][k]['kendall'] for k in ks] for d in DSS], float)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={'width_ratios': [1.6, 1]})
im = axs[0].imshow(K, cmap='RdBu', vmin=-1, vmax=1, aspect='auto')
for i in range(len(DSS)):
    for j in range(len(ks)): axs[0].text(j, i, f'{K[i, j]:.2f}', ha='center', va='center', fontsize=6.5)
axs[0].set_yticks(range(len(DSS))); axs[0].set_yticklabels([DSN[d] for d in DSS]); axs[0].set_xticks(range(len(ks)))
axs[0].set_xticklabels([k.replace(' (lower better)', '↓').replace('Robustness drop', 'Robust. drop').replace('Boundary accuracy', 'Boundary acc.') for k in ks], rotation=25, ha='right')
axs[0].set_title('Kendall τ with the mIoU ranking', fontsize=8); fig.colorbar(im, ax=axs[0], fraction=.04)
for d in DSS:
    es = sorted(AB['A6_epochs'][d], key=int); axs[1].plot([int(e) for e in es], [AB['A6_epochs'][d][e]['kendall'] for e in es], 'o-', ms=3, color=COL[d], label=DSN[d])
axs[1].set_xlabel('Training epochs used for ranking'); axs[1].set_ylabel('Kendall τ vs final test ranking'); axs[1].set_ylim(0, 1.02); axs[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f'{FIG}/fig6_metrics_epochs.png', dpi=600); plt.close()
print('figures:', sorted(os.listdir(FIG)))
