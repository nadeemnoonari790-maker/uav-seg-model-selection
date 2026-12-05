# Image-level bootstrap statistics (runs on a Kaggle CPU notebook, where the per-image confusion matrices live).
# For each dataset: P(best) under joint resampling of test images and seeds, CIs of seed-averaged mIoU
# differences between rank-adjacent models, the set of models tied with the top model, and the effect of
# test-set size (ablation A5). Failed runs are absent and are simply not resampled.
# Usage: python boot.py <dir_with_res_folders> <out.json>
import sys, glob, os, re, json, numpy as np

EXCL = {'sdd': [0], 'aero': [], 'uavid': []}
B = 2000; RNG = np.random.default_rng(2026)


def miou_batch(cm, ex):          # cm: (..., C, C) -> mIoU over non-excluded classes present in GT
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    gt = cm.sum(-1).astype(float); pr = cm.sum(-2).astype(float)
    den = gt + pr - tp; keep = np.ones(cm.shape[-1], bool); keep[ex] = False
    valid = (gt > 0) & keep
    iou = np.where(den > 0, tp / np.maximum(den, 1), 0.0)
    return (iou * valid).sum(-1) / np.maximum(valid.sum(-1), 1)


def run(root, out):
    R = {}
    for ds in ('sdd', 'aero', 'uavid'):
        files = glob.glob(f'{root}/**/{ds}__*__s*_cms.npy', recursive=True)
        if not files: continue
        C = {}
        for f in files:
            m, s = re.match(rf'{ds}__(.+)__s(\d+)_cms\.npy', os.path.basename(f)).groups(); C.setdefault(m, {})[int(s)] = np.load(f).astype(np.int64)
        M = sorted(C); ex = EXCL[ds]; nimg = next(iter(C[M[0]].values())).shape[0]
        seeds = {m: sorted(C[m]) for m in M}
        point = {m: float(np.mean([miou_batch(C[m][s].sum(0), ex) for s in seeds[m]])) * 100 for m in M}
        order = sorted(M, key=lambda m: -point[m])
        # joint image + seed bootstrap -> P(best)
        wins = {m: 0 for m in M}; seedavg = np.zeros((B, len(M)))
        for b in range(B):
            idx = RNG.integers(0, nimg, nimg)
            vals = []
            for j, m in enumerate(M):
                s = seeds[m][RNG.integers(0, len(seeds[m]))]
                vals.append(miou_batch(C[m][s][idx].sum(0), ex))
                seedavg[b, j] = np.mean([miou_batch(C[m][t][idx].sum(0), ex) for t in seeds[m]]) * 100
            wins[M[int(np.argmax(vals))]] += 1
        p_best = {m: wins[m] / B for m in M}
        col = {m: j for j, m in enumerate(M)}
        adj = []
        for a, c in zip(order[:-1], order[1:]):
            d = seedavg[:, col[a]] - seedavg[:, col[c]]; lo, hi = np.percentile(d, [2.5, 97.5])
            adj.append({'pair': [a, c], 'diff': point[a] - point[c], 'ci': [float(lo), float(hi)], 'separated': bool(lo > 0)})
        top = order[0]
        tied = [m for m in M if m != top and np.percentile(seedavg[:, col[top]] - seedavg[:, col[m]], 2.5) <= 0]
        ci_each = {m: [float(x) for x in np.percentile(seedavg[:, col[m]], [2.5, 97.5])] for m in M}
        # A5: test-set size
        a5 = {}
        for frac in (.25, .5, 1.0):
            k = max(5, int(round(frac * nimg))); w = {m: 0 for m in M}
            for b in range(1000):
                idx = RNG.choice(nimg, k, replace=True)
                vals = [miou_batch(C[m][seeds[m][RNG.integers(0, len(seeds[m]))]][idx].sum(0), ex) for m in M]
                w[M[int(np.argmax(vals))]] += 1
            p = np.array(list(w.values())) / 1000; pz = p[p > 0]
            a5[str(frac)] = {'n_images': k, 'max_p_best': float(p.max()), 'entropy_bits': float(-(pz * np.log2(pz)).sum()), 'argmax': max(w, key=w.get)}
        R[ds] = {'n_test_images': int(nimg), 'seeds': seeds, 'point_miou': point, 'order': order, 'p_best': p_best,
                 'adjacent': adj, 'n_separated_adjacent': int(sum(a['separated'] for a in adj)), 'tied_with_top': tied,
                 'ci95_seedavg': ci_each, 'A5': a5}
        print(ds, 'done', nimg, 'images', flush=True)
    json.dump(R, open(out, 'w'), indent=1)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
