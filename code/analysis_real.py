# Analysis of the real benchmark (3 UAV datasets x 10 models x 3 seeds).
# Inputs : real/compact_{ds}.json (verified transfers of the Kaggle summaries), optional real/boot.json (image bootstrap).
# Output : real/analysis.json.  Failed runs are treated as missing (NaN) and counted separately.
import json, itertools, os, sys
import numpy as np
from scipy import stats
from scipy.optimize import linprog

D_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
DSS = [d for d in ('sdd', 'aero', 'uavid') if os.path.exists(f'{D_DIR}/compact_{d}.json')]
MODELS = ['unet_r34', 'unet_r50', 'unetpp_r34', 'fpn_r50', 'pspnet_r50', 'dlv3p_r50', 'dlv3p_r101', 'manet_r50', 'segformer_b0', 'segformer_b2']
SEEDS = [0, 1, 2]
FIELDS = ['model', 'seed', 'miou', 'per_class_iou', 'mdice', 'oa', 'ece', 'boundary_acc', 'interior_acc', 'moran_mean',
          'robust_drop_pct', 'flip_mean', 'best_val_miou', 'val_curve', 'train_sec', 'robustness', 'flip_rate']
SCEN = {'Balanced': (.5, .3, .2), 'Accuracy': (.7, .2, .1), 'Speed': (.3, .5, .2), 'Lightweight': (.3, .3, .4)}
RNG = np.random.default_rng(2026)
n = len(MODELS)


def load():
    P = {}
    for d in DSS:
        J = json.load(open(f'{D_DIR}/compact_{d}.json'))
        runs = {(r[0], r[1]): dict(zip(FIELDS, r)) for r in J['runs']}
        arr = lambda key, scale=1: np.array([[runs[(m, s)][key] * scale if (m, s) in runs else np.nan for s in SEEDS] for m in MODELS], float)
        P[d] = {'runs': runs, 'X': arr('miou', 100), 'mdice': arr('mdice', 100), 'oa': arr('oa', 100), 'ece': arr('ece'),
                'bacc': arr('boundary_acc', 100), 'iacc': arr('interior_acc', 100), 'drop': arr('robust_drop_pct'),
                'flip': arr('flip_mean', 100), 'val': arr('best_val_miou', 100), 'moran': arr('moran_mean'), 'tsec': arr('train_sec'),
                'cost': {m: dict(zip(['params_M', 'gmacs', 'fps_fp32', 'fps_fp16'], J['cost'][m])) for m in MODELS}}
        P[d]['failed'] = [f'{m}_s{s}' for m in MODELS for s in SEEDS if (m, s) not in runs]
        # numerically degenerate runs: validation collapsed during training (val mIoU < 5% after having exceeded 20%)
        deg = []
        for (m, s), r in runs.items():
            vc = np.array(r['val_curve'])
            if vc.max() > .2 and (vc < .05).any(): deg.append({'run': f'{m}_s{s}', 'collapse_epoch': int(np.argmax((vc < .05) & (np.arange(len(vc)) > np.argmax(vc > .2)))) + 1})
        P[d]['degenerate'] = deg
    return P


nm = lambda a: np.nanmean(a, 1)
def nsd(a): return np.array([np.nanstd(r, ddof=1) if np.sum(~np.isnan(r)) > 1 else np.nan for r in a])
def kt(a, b):
    ok = ~(np.isnan(a) | np.isnan(b)); t, p = stats.kendalltau(a[ok], b[ok]); return float(t), float(p)
def sp(a, b):
    ok = ~(np.isnan(a) | np.isnan(b)); r, p = stats.spearmanr(a[ok], b[ok]); return float(r), float(p)


def per_dataset(d, p, boot):
    X = p['X']; mean = nm(X); sd = nsd(X)
    o = {'mean': mean, 'sd': sd, 'min': np.nanmin(X, 1), 'max': np.nanmax(X, 1), 'range': np.nanmax(X, 1) - np.nanmin(X, 1),
         'n_ok': (~np.isnan(X)).sum(1), 'failed': p['failed'], 'degenerate': p['degenerate']}
    for k in ('mdice', 'oa', 'ece', 'bacc', 'iacc', 'drop', 'flip', 'val', 'moran', 'tsec'): o[k] = nm(p[k])
    o['bi_gap'] = o['iacc'] - o['bacc']
    o['seed_winners'] = [MODELS[int(np.nanargmax(X[:, j]))] for j in range(len(SEEDS))]
    o['seed_kendall'] = [kt(X[:, i], X[:, j])[0] for i, j in itertools.combinations(range(len(SEEDS)), 2)]
    o['rank'] = stats.rankdata(-mean, method='min')
    o['val_test'] = sp(o['val'], mean)
    o['corr_with_miou'] = {k: sp(mean, o[k]) for k in ('ece', 'drop', 'flip', 'bacc', 'bi_gap', 'moran')}
    o['seed_range_max'] = float(np.nanmax(o['range'])); o['seed_range_median'] = float(np.nanmedian(o['range']))
    if boot and d in boot:
        b = boot[d]; o['p_best'] = np.array([b['p_best'].get(m, 0) for m in MODELS]); o['boot'] = b
    else:
        w = np.zeros(n)
        for j in range(len(SEEDS)): w[np.nanargmax(X[:, j])] += 1
        o['p_best'] = w / len(SEEDS)
    return o


def lcb(Xs, conf=.9):
    """Reliability-aware score: lower confidence bound of the mean z-scored mIoU over all (dataset, seed) observations."""
    Z = np.concatenate([(x - np.nanmean(x)) / np.nanstd(x) for x in Xs], 1)
    out = np.full(len(Z), -np.inf)
    for i, z in enumerate(Z):
        z = z[~np.isnan(z)]
        if len(z) > 1: out[i] = z.mean() - z.std(ddof=1) / np.sqrt(len(z)) * stats.t.ppf(conf, len(z) - 1)
    return out


def regret(P):
    tg = {d: nm(P[d]['X']) for d in DSS}
    reg = lambda t, j: float(np.nanmax(tg[t]) - tg[t][j])
    out = {}
    # in-domain: choose on one seed, evaluate on the mean of the remaining seeds of the same dataset
    r = []
    for d in DSS:
        X = P[d]['X']
        for s in range(len(SEEDS)):
            if np.all(np.isnan(X[:, s])): continue
            j = int(np.nanargmax(X[:, s])); rest = nm(X[:, [k for k in range(len(SEEDS)) if k != s]])
            r.append(float(np.nanmax(rest) - rest[j]))
    out['in_domain_single_seed'] = {'mean': float(np.mean(r)), 'max': float(np.max(r)), 'p_nonzero': float(np.mean(np.array(r) > 1e-9)), 'n': len(r)}
    pol = {}
    for t in DSS:
        srcs = [d for d in DSS if d != t]
        for s_ds in srcs:
            for s in range(len(SEEDS)):
                col = P[s_ds]['X'][:, s]
                if not np.all(np.isnan(col)): pol.setdefault('one_dataset_one_seed', []).append(reg(t, int(np.nanargmax(col))))
            pol.setdefault('one_dataset_seed_mean', []).append(reg(t, int(np.nanargmax(tg[s_ds]))))
        pol.setdefault('pooled_mean', []).append(reg(t, int(np.nanargmax(np.mean([tg[s] for s in srcs], 0)))))
        pol.setdefault('pooled_mean_rank', []).append(reg(t, int(np.argmin(np.mean([stats.rankdata(-tg[s]) for s in srcs], 0)))))
        Rm = np.array([[np.nanmax(tg[s]) - tg[s][j] for s in srcs] for j in range(n)])
        pol.setdefault('minimax_regret', []).append(reg(t, int(np.argmin(Rm.max(1)))))
        pol.setdefault('reliability_lcb', []).append(reg(t, int(np.argmax(lcb([P[s]['X'] for s in srcs])))))
        pol.setdefault('random_expected', []).append(float(np.mean([reg(t, j) for j in range(n)])))
        out.setdefault('chosen', {})[t] = {'pooled_mean': MODELS[int(np.nanargmax(np.mean([tg[s] for s in srcs], 0)))],
                                           'reliability_lcb': MODELS[int(np.argmax(lcb([P[s]['X'] for s in srcs])))], 'target_best': MODELS[int(np.nanargmax(tg[t]))]}
    out['transfer'] = {k: {'mean': float(np.mean(v)), 'max': float(np.max(v)), 'n': len(v), 'values': v} for k, v in pol.items()}
    return out


def pareto(mi, f, sz):
    return [not any(mi[j] >= mi[i] and f[j] >= f[i] and sz[j] <= sz[i] and (mi[j] > mi[i] or f[j] > f[i] or sz[j] < sz[i]) for j in range(len(mi)) if j != i) for i in range(len(mi))]


def selectable(mi, f, sz):
    nz = lambda v: (v - v.min()) / (v.max() - v.min())
    F = np.stack([nz(mi), nz(f), -nz(sz)], 1); out = []
    for i in range(len(F)):
        A = [np.r_[-(F[i] - F[j]), 1.0] for j in range(len(F)) if j != i]
        res = linprog(c=[0, 0, 0, -1], A_ub=np.array(A), b_ub=np.zeros(len(A)), A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, 1)] * 3 + [(None, 1)])
        out.append(bool(res.success and -res.fun > 1e-9))
    return out


def sei(mi, f, sz, w, norm='mm'):
    if norm == 'mm': z = lambda v: (v - v.min()) / (v.max() - v.min())
    else: z = lambda v: (v - v.mean()) / v.std()
    return 100 * (w[0] * z(mi) + w[1] * z(f) - w[2] * z(sz))


def efficiency(P, O):
    out = {}
    for d in DSS:
        c = P[d]['cost']; f16 = np.array([c[m]['fps_fp16'] for m in MODELS]); f32 = np.array([c[m]['fps_fp32'] for m in MODELS])
        sz = np.array([c[m]['params_M'] for m in MODELS]); gm = np.array([c[m]['gmacs'] for m in MODELS]); mi = O[d]['mean']; X = P[d]['X']
        e = {'fps_fp16': f16, 'fps_fp32': f32, 'params_M': sz, 'gmacs': gm, 'pareto': pareto(mi, f16, sz), 'selectable': selectable(mi, f16, sz), 'winners': {}, 'retention': {}, 'A7': {}}
        for k, w in SCEN.items():
            e['winners'][k] = MODELS[int(np.argmax(sei(mi, f16, sz, w)))]
            cnt = {}
            for b in range(2000):
                mm = np.array([RNG.choice(r[~np.isnan(r)]) for r in X]); win = MODELS[int(np.argmax(sei(mm, f16, sz, w)))]; cnt[win] = cnt.get(win, 0) + 1
            e['retention'][k] = cnt.get(e['winners'][k], 0) / 2000
            v = {'minmax|fp16|params': MODELS[int(np.argmax(sei(mi, f16, sz, w)))], 'minmax|fp32|params': MODELS[int(np.argmax(sei(mi, f32, sz, w)))],
                 'minmax|fp16|gmacs': MODELS[int(np.argmax(sei(mi, f16, gm, w)))], 'zscore|fp16|params': MODELS[int(np.argmax(sei(mi, f16, sz, w, 'z')))]}
            e['A7'][k] = {'variants': v, 'n_distinct': len(set(v.values()))}
        out[d] = e
    out['_agreement'] = {k: sorted({out[d]['winners'][k] for d in DSS}) for k in SCEN}
    return out


def ablations(P, O):
    A = {}
    a1 = {}
    for k in (1, 2):
        regs, agree, taus = [], [], []
        for d in DSS:
            X = P[d]['X']
            for sub in itertools.combinations(range(len(SEEDS)), k):
                rest = [s for s in range(len(SEEDS)) if s not in sub]
                sel = nm(X[:, list(sub)]); ho = nm(X[:, rest])
                ok = ~(np.isnan(sel) | np.isnan(ho)); js = np.where(ok)[0]
                jsel = js[np.argmax(sel[ok])]; jho = js[np.argmax(ho[ok])]
                regs.append(float(ho[jho] - ho[jsel])); agree.append(int(jsel == jho)); taus.append(kt(sel, ho)[0])
        a1[k] = {'regret_mean': float(np.mean(regs)), 'regret_max': float(np.max(regs)), 'top1_agree': float(np.mean(agree)), 'kendall_vs_heldout': float(np.mean(taus)), 'n': len(regs)}
    A['A1_seeds'] = a1
    if len(DSS) > 1:
        a4 = {}
        for conf in (.8, .9, .95):
            r = []
            for t in DSS:
                tg = O[t]['mean']; j = int(np.argmax(lcb([P[s]['X'] for s in DSS if s != t], conf))); r.append(float(np.nanmax(tg) - tg[j]))
            a4[str(conf)] = {'mean': float(np.mean(r)), 'values': r}
        A['A4_lcb_conf'] = a4
    a6 = {}
    for d in DSS:
        runs = P[d]['runs']; fin = O[d]['mean']; a6[d] = {}
        for e in (5, 10, 15, 20, 25, 30):
            v = np.array([np.nanmean([max(runs[(m, s)]['val_curve'][:e]) for s in SEEDS if (m, s) in runs]) for m in MODELS])
            a6[d][str(e)] = {'kendall': kt(v, fin)[0], 'top1_agree': bool(np.argmax(v) == np.nanargmax(fin)), 'top1': MODELS[int(np.argmax(v))]}
    A['A6_epochs'] = a6
    a8 = {}
    for d in DSS:
        o = O[d]; base = o['mean']
        alt = {'mDice': o['mdice'], 'OA': o['oa'], 'ECE (lower better)': -o['ece'], 'Robustness drop (lower better)': -o['drop'],
               'Flip rate (lower better)': -o['flip'], 'Boundary accuracy': o['bacc']}
        a8[d] = {k: {'kendall': kt(base, v)[0], 'winner': MODELS[int(np.nanargmax(v))]} for k, v in alt.items()}
        a8[d]['mIoU winner'] = MODELS[int(np.nanargmax(base))]
    A['A8_metric'] = a8
    return A


SIGNALS = {'mIoU': ('mean', 1), 'mDice': ('mdice', 1), 'ECE': ('ece', -1), 'Robustness drop': ('drop', -1), 'Flip rate': ('flip', -1),
           'Boundary accuracy': ('bacc', 1), 'Seed SD': ('sd', -1)}


def transferability(O):
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    F = {d: {k: z(s * np.asarray(O[d][key], float)) for k, (key, s) in SIGNALS.items()} for d in DSS}
    out = {'per_signal': {}, 'composite': {}}
    for k in SIGNALS:
        rho, rg = [], []
        for t in DSS:
            f = np.nanmean([F[s][k] for s in DSS if s != t], 0); tg = O[t]['mean']
            rho.append(sp(f, tg)[0]); rg.append(float(np.nanmax(tg) - tg[int(np.nanargmax(f))]))
        out['per_signal'][k] = {'spearman_mean': float(np.mean(rho)), 'spearman_folds': rho, 'regret_mean': float(np.mean(rg)), 'regret_folds': rg}
    for name, ks in {'mIoU only': ['mIoU'], 'mIoU + calibration': ['mIoU', 'ECE'], 'mIoU + robustness + stability': ['mIoU', 'Robustness drop', 'Flip rate'],
                     'mIoU + seed stability': ['mIoU', 'Seed SD'], 'mIoU + all reliability signals': ['mIoU', 'ECE', 'Robustness drop', 'Flip rate', 'Boundary accuracy', 'Seed SD']}.items():
        rho, rg = [], []
        for t in DSS:
            f = np.nanmean([np.nanmean([F[s][k] for k in ks], 0) for s in DSS if s != t], 0); tg = O[t]['mean']
            rho.append(sp(f, tg)[0]); rg.append(float(np.nanmax(tg) - tg[int(np.nanargmax(f))]))
        out['composite'][name] = {'spearman_mean': float(np.mean(rho)), 'regret_mean': float(np.mean(rg)), 'regret_folds': rg}
    return out


def constrained(P, O):
    out = {}
    cons = {'none': lambda c: True, 'FPS>=60': lambda c: c['fps_fp16'] >= 60, 'FPS>=100': lambda c: c['fps_fp16'] >= 100, 'Params<=30M': lambda c: c['params_M'] <= 30}
    for cn, ok in cons.items():
        res = {'one_dataset_one_seed': [], 'one_dataset_seed_mean': [], 'reliability_lcb': []}; feas = {}
        for t in DSS:
            Fi = [i for i, m in enumerate(MODELS) if ok(P[t]['cost'][m])]; feas[t] = [MODELS[i] for i in Fi]
            tg = O[t]['mean'][Fi]; best = np.nanmax(tg)
            for s_ds in [d for d in DSS if d != t]:
                Xs = P[s_ds]['X'][Fi]
                for j in range(len(SEEDS)):
                    if not np.all(np.isnan(Xs[:, j])): res['one_dataset_one_seed'].append(float(best - tg[int(np.nanargmax(Xs[:, j]))]))
                res['one_dataset_seed_mean'].append(float(best - tg[int(np.nanargmax(nm(Xs)))]))
            res['reliability_lcb'].append(float(best - tg[int(np.argmax(lcb([P[s]['X'][Fi] for s in DSS if s != t])))]))
        out[cn] = {k: {'mean': float(np.mean(v)), 'max': float(np.max(v))} for k, v in res.items()}; out[cn]['feasible'] = feas
    return out


def constrained_detail(P, O):
    """Per held-out target dataset: which feasible model each selection rule picks from the two source datasets, and its regret."""
    cons = {'none': lambda c: True, 'FPS>=60': lambda c: c['fps_fp16'] >= 60, 'FPS>=100': lambda c: c['fps_fp16'] >= 100, 'Params<=30M': lambda c: c['params_M'] <= 30}
    out = {}
    for cn, ok in cons.items():
        out[cn] = {}
        for t in DSS:
            Fi = [i for i, m in enumerate(MODELS) if ok(P[t]['cost'][m])]; names = [MODELS[i] for i in Fi]
            tg = O[t]['mean'][Fi]; best = float(np.nanmax(tg)); srcs = [d for d in DSS if d != t]
            mu = {s: nm(P[s]['X'][Fi]) for s in srcs}
            pick = {}
            for s in srcs: pick[f'source_{s}'] = int(np.nanargmax(mu[s]))
            pick['pooled_z'] = int(np.nanargmax(np.mean([(mu[s] - np.nanmean(mu[s])) / np.nanstd(mu[s]) for s in srcs], 0)))
            pick['mean_rank'] = int(np.argmin(np.mean([stats.rankdata(-np.nan_to_num(mu[s], nan=-1e9)) for s in srcs], 0)))
            pick['minimax'] = int(np.argmin(np.max([np.nanmax(mu[s]) - mu[s] for s in srcs], 0)))
            pick['reliability_lcb'] = int(np.argmax(lcb([P[s]['X'][Fi] for s in srcs])))
            res = {k: {'model': names[v], 'regret': best - float(tg[v])} for k, v in pick.items()}
            res['random_expected'] = {'model': None, 'regret': float(np.nanmean(best - tg))}
            out[cn][t] = {'target_best': names[int(np.nanargmax(tg))], 'target_best_miou': best, 'n_feasible': len(Fi), 'rules': res}
    return out


def tojson(o):
    if isinstance(o, dict): return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tojson(v) for v in o]
    if isinstance(o, np.ndarray): return [tojson(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


if __name__ == '__main__':
    P = load(); boot = json.load(open(f'{D_DIR}/boot.json')) if os.path.exists(f'{D_DIR}/boot.json') else None
    O = {d: per_dataset(d, P[d], boot) for d in DSS}
    A = {'datasets': DSS, 'models': MODELS, 'per_dataset': O, 'efficiency': efficiency(P, O), 'ablations': ablations(P, O)}
    if len(DSS) > 1:
        M = np.array([O[d]['mean'] for d in DSS]); R = np.array([stats.rankdata(-r) for r in M]); m_, n_ = R.shape
        W = 12 * np.sum((R.sum(0) - m_ * (n_ + 1) / 2) ** 2) / (m_ ** 2 * (n_ ** 3 - n_))
        A['cross'] = {'kendall_W': float(W), 'pairs': {f'{a}|{b}': {'kendall': kt(O[a]['mean'], O[b]['mean']), 'spearman': sp(O[a]['mean'], O[b]['mean']),
                      'top': [MODELS[int(np.nanargmax(O[a]['mean']))], MODELS[int(np.nanargmax(O[b]['mean']))]]} for a, b in itertools.combinations(DSS, 2)}}
        A['regret'] = regret(P); A['N1_transferability'] = transferability(O); A['N3_constrained'] = constrained(P, O); A['N3_detail'] = constrained_detail(P, O)
    json.dump(tojson(A), open(f'{D_DIR}/analysis.json', 'w'), indent=1)
    for d in DSS:
        o = O[d]; idx = np.argsort(-o['mean'])
        print(f'== {d}  failed={o["failed"]}  degenerate={o["degenerate"]}  seed winners={o["seed_winners"]}  seed tau={np.round(o["seed_kendall"], 2)}')
        for i in idx: print(f'  {MODELS[i]:13s} {o["mean"][i]:6.2f} ± {o["sd"][i]:5.2f}  range {o["range"][i]:5.2f}  P(best) {o["p_best"][i]:.2f}  ECE {o["ece"][i]:.4f}  drop {o["drop"][i]:5.1f}  flip {o["flip"][i]:.2f}  bAcc {o["bacc"][i]:.1f}')
