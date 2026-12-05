# Additional figures (workflow, bootstrap CIs, robustness/calibration, regret-vs-threshold sweep, per-class IoU, training curves),
# all computed from the verified result files.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import analysis_real as A
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6})
NAME = {'unet_r34': 'U-Net (R34)', 'unet_r50': 'U-Net (R50)', 'unetpp_r34': 'UNet++ (R34)', 'fpn_r50': 'FPN (R50)', 'pspnet_r50': 'PSPNet (R50)',
        'dlv3p_r50': 'DeepLabV3+ (R50)', 'dlv3p_r101': 'DeepLabV3+ (R101)', 'manet_r50': 'MA-Net (R50)', 'segformer_b0': 'SegFormer-B0', 'segformer_b2': 'SegFormer-B2'}
DSN = {'sdd': 'SDD', 'aero': 'Aeroscapes', 'uavid': 'UAVid'}; COL = {'sdd': '#1b6ca8', 'aero': '#c0392b', 'uavid': '#2a7f62'}
M = A.MODELS; DSS = A.DSS
P = A.load(); O = {d: A.per_dataset(d, P[d], None) for d in DSS}
R = {d: json.load(open(f'{D}/compact_{d}.json'))['runs'] for d in DSS}
BS = json.load(open(f'{D}/boot_summary.json'))

# ---- Fig 1: study workflow
fig, ax = plt.subplots(figsize=(7.6, 2.9)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 36)
def bx(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=c, ec='#444', lw=.7)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=5.8, linespacing=1.3)
def ar(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8, color='#444', lw=.8))
bx(1, 20, 17, 14, '3 UAV datasets\nSDD · Aeroscapes · UAVid\n(nadir/oblique, 6–12 classes)', '#eef3f8')
bx(1, 2, 17, 14, '10 architectures\n8 CNNs + 2 SegFormers\n× 3 seeds', '#eef3f8')
bx(23, 9, 17, 18, 'One protocol\n30 epochs, AdamW, AMP\n256 × 256 tiles\n→ 90 runs (2 × T4)', '#fff7e6')
bx(45, 20, 23, 14, 'Per-run evaluation\nmIoU · mDice · OA · ECE\nboundary accuracy\n10 corruptions · flip rate\nparams · GMACs · FPS', '#eef7ee')
bx(45, 2, 23, 14, 'Within-dataset reliability\nimage + seed bootstrap\nP(best), ties\nseparable rank pairs\nKendall τ / W', '#eef7ee')
bx(73, 20, 26, 14, 'Leave-one-dataset-out selection\nrules: single run, z-score, rank,\nminimax, LCB\nregret under FPS / params limits', '#fbeeee')
bx(73, 2, 26, 14, 'Why does selection fail?\nper-class IoU (class shift)\nsignal transfer (ρ)\nablations A1–A8', '#fbeeee')
ar(18.5, 27, 23, 22); ar(18.5, 9, 23, 14); ar(40.5, 21, 45, 26); ar(40.5, 15, 45, 9); ar(68.5, 27, 73, 27); ar(68.5, 9, 73, 9); ar(86, 19.6, 86, 16.4)
fig.savefig(f'{FIG}/figA_workflow.png', dpi=600, bbox_inches='tight'); plt.close()

# ---- Fig: bootstrap forest plot of adjacent-pair differences
fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.9))
for ax, d in zip(axs, DSS):
    adj = BS[d]['adj']
    for k, (a, b, df, lo, hi, sep) in enumerate(adj):
        y = len(adj) - 1 - k; c = COL[d] if sep else '#999'
        ax.plot([lo, hi], [y, y], color=c, lw=1.6); ax.plot(df, y, 'o', color=c, ms=3.5, mfc=c if sep else 'white')
    ax.axvline(0, color='k', lw=.6, ls='--')
    ax.set_yticks(range(len(adj))); ax.set_yticklabels([f'{NAME[a]} − {NAME[b]}' .replace(' (', '(') for a, b, *_ in adj][::-1], fontsize=5.6)
    ax.set_xlabel('mIoU difference (pts), 95% CI'); ax.set_title(f"{DSN[d]}: {BS[d]['nsep']} of 9 separable", fontsize=8)
fig.tight_layout(w_pad=0.5); fig.savefig(f'{FIG}/figB_bootstrap_ci.png', dpi=600, bbox_inches='tight'); plt.close()

# ---- Fig: robustness per corruption (averaged over datasets & seeds) + ECE vs mIoU
cor = ['gaussian_noise', 'salt_pepper', 'motion_blur', 'jpeg', 'rain', 'low_contrast', 'over_exposure', 'fog', 'under_exposure', 'shadow']
CN = {'gaussian_noise': 'Gauss. noise', 'salt_pepper': 'Salt & pepper', 'motion_blur': 'Motion blur', 'jpeg': 'JPEG', 'rain': 'Rain', 'low_contrast': 'Low contrast',
      'over_exposure': 'Over-exp.', 'fog': 'Fog', 'under_exposure': 'Under-exp.', 'shadow': 'Shadow'}
H = np.zeros((len(M), len(cor)))
for i, m in enumerate(M):
    for j, c in enumerate(cor):
        v = [100 * (1 - r[15][c] / r[15]['clean']) for d in DSS for r in R[d] if r[0] == m and r[15]['clean'] > .05]
        H[i, j] = np.mean(v)
o = np.argsort(H.mean(1))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={'width_ratios': [1.35, 1]})
im = a1.imshow(H[o], cmap='Reds', vmin=0, vmax=90, aspect='auto')
for i in range(len(M)):
    for j in range(len(cor)): a1.text(j, i, f'{H[o][i, j]:.0f}', ha='center', va='center', fontsize=5.5, color='white' if H[o][i, j] > 55 else 'k')
a1.set_xticks(range(len(cor))); a1.set_xticklabels([CN[c] for c in cor], rotation=45, ha='right', fontsize=6); a1.set_yticks(range(len(M))); a1.set_yticklabels([NAME[M[i]] for i in o], fontsize=6.5)
a1.set_title('(a) Relative mIoU drop under corruption (%)', fontsize=8); plt.colorbar(im, ax=a1, fraction=.04, pad=.02)
for d in DSS:
    a2.scatter(O[d]['ece'] * 100, O[d]['mean'], s=14, color=COL[d], label=DSN[d], edgecolor='k', lw=.3)
    i2 = M.index('segformer_b2'); a2.annotate('SF-B2', (O[d]['ece'][i2] * 100, O[d]['mean'][i2]), fontsize=5.5, xytext=(3, 2), textcoords='offset points')
a2.set_xlabel('ECE (× 100)'); a2.set_ylabel('Test mIoU (%)'); a2.legend(fontsize=6, frameon=False); a2.set_title('(b) Calibration vs accuracy (seed means)', fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/figC_robust_calib.png', dpi=600); plt.close()

# ---- Fig: regret as a function of the throughput floor (sweep), leave-one-dataset-out
th = np.arange(0, 241, 5)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
sweep = {}
for ax, t in zip(axs, DSS):
    srcs = [s for s in DSS if s != t]; rz, rl, rr, rs = [], [], [], []
    for T in th:
        Fi = [i for i, m in enumerate(M) if P[t]['cost'][m]['fps_fp16'] >= T]
        if len(Fi) < 2: rz.append(np.nan); rl.append(np.nan); rr.append(np.nan); rs.append(np.nan); continue
        tg = O[t]['mean'][Fi]; best = np.nanmax(tg); mu = {s: A.nm(P[s]['X'][Fi]) for s in srcs}
        jz = int(np.nanargmax(np.mean([(mu[s] - np.nanmean(mu[s])) / np.nanstd(mu[s]) for s in srcs], 0)))
        jl = int(np.argmax(A.lcb([P[s]['X'][Fi] for s in srcs])))
        rz.append(best - tg[jz]); rl.append(best - tg[jl]); rr.append(np.nanmean(best - tg)); rs.append(np.mean([best - tg[int(np.nanargmax(mu[s]))] for s in srcs]))
    sweep[t] = {'th': th.tolist(), 'pooled_z': rz, 'lcb': rl, 'random': rr, 'single': rs}
    ax.step(th, rr, where='post', color='#999', ls='--', lw=1, label='Random choice (expected)')
    ax.step(th, rs, where='post', color='#7f7f7f', lw=1, label='One source dataset (avg.)')
    ax.step(th, rz, where='post', color='#3d3d3d', lw=1.4, label='Two sources, mean z-score')
    ax.step(th, rl, where='post', color='#1b6ca8', lw=1.2, ls=':', label='Two sources, LCB')
    ax.axvline(44, color=COL['aero'], lw=.6, alpha=.6); ax.text(46, 15.3, 'SF-B2\nexcluded', fontsize=5.5, color=COL['aero'], va='top')
    ax.set_title(f'{DSN[t]} held out', fontsize=8); ax.set_xlabel('Throughput floor (fp16 images/s)'); ax.set_ylim(-.5, 16)
axs[0].set_ylabel('Selection regret (mIoU pts)'); axs[0].legend(fontsize=5.5, frameon=False, loc='upper left', bbox_to_anchor=(0, .82))
fig.tight_layout(); fig.savefig(f'{FIG}/figD_regret_sweep.png', dpi=600); plt.close()
json.dump(sweep, open(f'{D}/regret_sweep.json', 'w'), default=float)

# ---- Fig: per-class IoU heatmaps (Aeroscapes, UAVid)
CLS = {'aero': ['background', 'person', 'bike', 'car', 'drone', 'boat', 'animal', 'obstacle', 'construction', 'vegetation', 'road', 'sky'],
       'uavid': ['clutter', 'building', 'road', 'static car', 'tree', 'low veg.', 'human', 'moving car']}
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={'width_ratios': [12, 8]}); fig.subplots_adjust(wspace=0.42)
for ax, d in zip(axs, ['aero', 'uavid']):
    Q = np.array([np.mean([r[3] for r in R[d] if r[0] == m], 0) for m in M]) * 100
    o2 = np.argsort(-O[d]['mean'])
    im = ax.imshow(Q[o2], cmap='viridis', vmin=0, vmax=100, aspect='auto')
    for i in range(len(M)):
        for j in range(Q.shape[1]):
            v = Q[o2][i, j]; ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=5.2, color='white' if v < 60 else 'k', weight='bold' if v < .5 else None)
    ax.set_xticks(range(Q.shape[1])); ax.set_xticklabels(CLS[d], rotation=45, ha='right', fontsize=6); ax.set_yticks(range(len(M))); ax.set_yticklabels([NAME[M[i]] for i in o2], fontsize=6)
    ax.set_title(f'{DSN[d]}: per-class IoU (%)', fontsize=8)
plt.colorbar(im, ax=axs, fraction=.025, pad=.02)
fig.savefig(f'{FIG}/figE_perclass.png', dpi=600, bbox_inches='tight'); plt.close()

# ---- Fig: validation curves (seed means, with MA-Net seeds individually)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
cmap = plt.get_cmap('tab10')
for ax, d in zip(axs, DSS):
    for i, m in enumerate(M):
        cur = [r[13] for r in R[d] if r[0] == m]
        if m == 'manet_r50':
            for k, c in enumerate(cur): ax.plot(range(1, 31), np.array(c) * 100, color='k', lw=.8, ls=['-', '--', ':'][k % 3], label='MA-Net (R50), each seed' if k == 0 else None)
        else:
            ax.plot(range(1, 31), np.mean(cur, 0) * 100, color=cmap(i), lw=.9, label=NAME[m])
    ax.set_title(DSN[d], fontsize=8); ax.set_xlabel('Epoch'); ax.set_ylim(0, None)
axs[0].set_ylabel('Validation mIoU (%)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=5.6, frameon=False)
fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(f'{FIG}/figF_valcurves.png', dpi=600); plt.close()
print({t: [(T, round(v, 2)) for T, v in zip(sweep[t]['th'], sweep[t]['pooled_z'])] for t in DSS}); print({t: [(T, round(v, 2)) for T, v in zip(sweep[t]['th'], sweep[t]['pooled_z']) if v == v and v > 1][:3] for t in DSS})
