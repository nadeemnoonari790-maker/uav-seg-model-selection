"""Cross-dataset, multi-seed UAV segmentation benchmark (runs on Kaggle GPUs).
Usage:  python exp.py --dataset sdd|uavid|aero --models m1,m2 --seeds 0,1,2 --gpu 0 --out /kaggle/working/res
        python exp.py --dataset sdd --inspect        (print dataset layout only)
"""
import os, sys, json, time, glob, random, argparse, math, io, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ALL_MODELS = ['unet_r34', 'unet_r50', 'unetpp_r34', 'dlv3p_r50', 'dlv3p_r101', 'fpn_r50', 'pspnet_r50', 'manet_r50',
              'segformer_b0', 'segformer_b2']

# ------------------------------------------------------------------ datasets
SDD_MAP = np.zeros(256, np.int64)
for g, ids in {0: [0, 23], 1: [1, 2, 4], 2: [3], 3: [8, 19, 20], 4: [5, 7], 5: [9, 10, 11, 12],
               6: [6, 13, 14, 15, 16, 17, 18, 21, 22]}.items():
    SDD_MAP[ids] = g
CFG = {  # resize (W, H), number of classes, classes excluded from mIoU, tile size
    'sdd':   dict(size=(1024, 768), nc=7,  exclude=[0], names=['Background', 'Impervious', 'Low Vegetation', 'Vegetation', 'Water', 'Building', 'Other']),
    'uavid': dict(size=(1536, 768), nc=8,  exclude=[],  names=['Clutter', 'Building', 'Road', 'Static Car', 'Tree', 'Low Vegetation', 'Human', 'Moving Car']),
    'aero':  dict(size=(768, 512),  nc=12, exclude=[],  names=['Background', 'Person', 'Bike', 'Car', 'Drone', 'Boat', 'Animal', 'Obstacle', 'Construction', 'Vegetation', 'Road', 'Sky']),
}
TILE = 256

def find_dir(root, name):
    c = [p for p in glob.glob(f'{root}/**/{name}', recursive=True) if os.path.isdir(p)]
    c.sort(key=len)
    if not c: raise FileNotFoundError(f'{name} not found under {root}')
    return c[0]

def get_root(dataset, data_dir=None):
    if data_dir: return data_dir
    if dataset == 'sdd':
        for p in glob.glob('/kaggle/input/*semantic*drone*') + glob.glob('/kaggle/input/datasets/*/*semantic*drone*'):
            return p
        import kagglehub; return kagglehub.dataset_download('bulentsiyah/semantic-drone-dataset')
    if dataset == 'aero':
        for p in glob.glob('/kaggle/input/*aeroscapes*') + glob.glob('/kaggle/input/datasets/*/*aeroscapes*'):
            return p
        import kagglehub; return kagglehub.dataset_download('kooaslansefat/uav-segmentation-aeroscapes')
    if dataset == 'uavid':
        from huggingface_hub import snapshot_download
        return snapshot_download('dronefreak/UAVid-2020', repo_type='dataset', allow_patterns=['images/*', 'masks/*'],
                                 local_dir='/kaggle/tmp/uavid' if os.path.exists('/kaggle') else '/tmp/uavid', max_workers=8)

def list_splits(dataset, root, seed=42):
    """returns dict split -> list of (image_path, label_path); split fixed (seed 42) for every training seed"""
    rng = random.Random(seed)
    if dataset == 'sdd':
        idir, ldir = find_dir(root, 'original_images'), find_dir(root, 'label_images_semantic')
        pairs = [(p, os.path.join(ldir, os.path.basename(p)[:-4] + '.png')) for p in sorted(glob.glob(f'{idir}/*.jpg'))]
        rng.shuffle(pairs); n = len(pairs); a, b = int(.70 * n), int(.85 * n)
        return {'train': pairs[:a], 'val': pairs[a:b], 'test': pairs[b:]}
    if dataset == 'uavid':
        sp = {}
        for s, d in (('train', 'train'), ('val', 'val'), ('test', 'test')):
            ims = sorted(glob.glob(f'{root}/images/{d}/*.png'))
            sp[s] = [(p, p.replace('/images/', '/masks/')) for p in ims]
        return sp
    if dataset == 'aero':
        jd, sd = find_dir(root, 'JPEGImages'), find_dir(root, 'SegmentationClass')
        sets = glob.glob(f'{root}/**/trn.txt', recursive=True)
        if sets:
            trn = [l.strip() for l in open(sets[0]) if l.strip()]
            val = [l.strip() for l in open(sets[0].replace('trn.txt', 'val.txt')) if l.strip()]
        else:  # no official lists: deterministic 80/20 split
            names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{jd}/*.jpg')); rng2 = random.Random(0); rng2.shuffle(names)
            k = int(.8 * len(names)); trn, val = names[:k], names[k:]
        mk = lambda n: (f'{jd}/{n}.jpg', f'{sd}/{n}.png')
        trn = [mk(n) for n in trn]; rng.shuffle(trn)
        return {'val': trn[:100], 'train': trn[100:660], 'test': [mk(n) for n in val]}

def load_pair(dataset, ip, lp):
    W, H = CFG[dataset]['size']
    img = np.array(Image.open(ip).convert('RGB').resize((W, H), Image.BILINEAR))
    lab = np.array(Image.open(lp))
    if lab.ndim == 3: lab = lab[..., 0]
    if dataset == 'sdd': lab = SDD_MAP[lab]
    lab = np.array(Image.fromarray(lab.astype(np.uint8)).resize((W, H), Image.NEAREST)).astype(np.uint8)
    return img, lab

def load_split(dataset, pairs, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(lambda p: load_pair(dataset, *p), pairs))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])

def tiles_of(imgs, labs, max_bg=None):
    N, H, W, _ = imgs.shape; ti, tl = [], []
    for n in range(N):
        for y in range(0, H - TILE + 1, TILE):
            for x in range(0, W - TILE + 1, TILE):
                l = labs[n, y:y + TILE, x:x + TILE]
                if max_bg is not None and (l == 0).mean() > max_bg: continue
                ti.append(imgs[n, y:y + TILE, x:x + TILE]); tl.append(l)
    return np.stack(ti), np.stack(tl)

# ------------------------------------------------------------------ models
class HFSegformer(nn.Module):
    def __init__(self, variant, nc):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        if os.environ.get('NO_PRETRAINED'):
            a = {'b0': ([32, 64, 160, 256], [2, 2, 2, 2], 256), 'b2': ([64, 128, 320, 512], [3, 4, 6, 3], 768)}[variant]
            self.m = SegformerForSemanticSegmentation(SegformerConfig(hidden_sizes=a[0], depths=a[1], decoder_hidden_size=a[2], num_attention_heads=[1, 2, 5, 8], num_labels=nc))
        else:
            self.m = SegformerForSemanticSegmentation.from_pretrained(f'nvidia/mit-{variant}', num_labels=nc, ignore_mismatched_sizes=True)
    def forward(self, x):
        return F.interpolate(self.m(pixel_values=x).logits, size=x.shape[-2:], mode='bilinear', align_corners=False)

def build(name, nc, pretrained=True):
    import segmentation_models_pytorch as smp
    w = 'imagenet' if (pretrained and not os.environ.get('NO_PRETRAINED')) else None
    t = {'unet_r34': lambda: smp.Unet('resnet34', encoder_weights=w, classes=nc),
         'unet_r50': lambda: smp.Unet('resnet50', encoder_weights=w, classes=nc),
         'unetpp_r34': lambda: smp.UnetPlusPlus('resnet34', encoder_weights=w, classes=nc),
         'dlv3p_r50': lambda: smp.DeepLabV3Plus('resnet50', encoder_weights=w, classes=nc),
         'dlv3p_r101': lambda: smp.DeepLabV3Plus('resnet101', encoder_weights=w, classes=nc),
         'fpn_r50': lambda: smp.FPN('resnet50', encoder_weights=w, classes=nc),
         'pspnet_r50': lambda: smp.PSPNet('resnet50', encoder_weights=w, classes=nc),
         'manet_r50': lambda: smp.MAnet('resnet50', encoder_weights=w, classes=nc)}
    if name in t: return t[name]()
    if name.startswith('segformer_'): return HFSegformer(name.split('_')[1], nc)
    raise ValueError(name)

# ------------------------------------------------------------------ metrics helpers
def cm_of(pred, gt, nc):
    # pixels whose label is outside [0, nc) (e.g. UAVid test value 255 = 'unrecognized colour') are ignored
    g = gt.reshape(-1).astype(np.int64); p = pred.reshape(-1).astype(np.int64); k = (g >= 0) & (g < nc)
    return np.bincount(nc * g[k] + p[k], minlength=nc * nc).reshape(nc, nc)

def miou(cm, exclude):
    tp = np.diag(cm).astype(float); den = cm.sum(0) + cm.sum(1) - tp
    keep = [c for c in range(len(cm)) if c not in exclude and cm[c].sum() > 0]
    iou = tp / np.maximum(den, 1)
    return float(iou[keep].mean()), iou

def boundary_mask(lab, r=3):
    t = torch.from_numpy(lab.astype(np.float32))[None, None]
    mx = F.max_pool2d(t, 3, 1, 1); mn = -F.max_pool2d(-t, 3, 1, 1)
    edge = (mx != mn).float()
    return (F.max_pool2d(edge, 2 * r + 1, 1, r)[0, 0] > 0).numpy()

def morans_i(err, size=64):
    x = np.array(Image.fromarray(err.astype(np.uint8) * 255).resize((size, size), Image.BILINEAR)) > 127
    z = x.astype(float) - x.mean()
    if (z ** 2).sum() == 0: return float('nan')
    p = np.pad(z, 1); lag = sum(p[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    w = np.pad(np.ones_like(z), 1); W = sum(w[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)).sum()
    return float((z.size / W) * (z * lag).sum() / (z ** 2).sum())

# ------------------------------------------------------------------ corruptions (severity 3, Table 3 of the paper), x: 1x3xHxW in [0,1]
def corrupt(x, kind, rng):
    dev = x.device; H, W = x.shape[-2:]
    if kind == 'gaussian_noise': return (x + torch.from_numpy(rng.normal(0, .08, x.shape).astype(np.float32)).to(dev)).clamp(0, 1)
    if kind == 'motion_blur':
        k = np.zeros((9, 9), np.float32); a = rng.uniform(0, np.pi)
        for t in np.linspace(-4, 4, 33): k[int(round(4 + t * np.sin(a))), int(round(4 + t * np.cos(a)))] = 1
        k = torch.from_numpy(k / k.sum()).to(dev)[None, None].repeat(3, 1, 1, 1)
        return F.conv2d(F.pad(x, (4, 4, 4, 4), mode='reflect'), k, groups=3)
    if kind == 'fog': return x * .6 + .9 * .4
    if kind == 'over_exposure': return (x * 1.4).clamp(0, 1)
    if kind == 'under_exposure': return x * .6
    if kind == 'low_contrast': m = x.mean((2, 3), keepdim=True); return (x - m) * .5 + m
    if kind == 'salt_pepper':
        r = torch.from_numpy(rng.random((1, 1, H, W)).astype(np.float32)).to(dev); y = x.clone()
        y = torch.where(r < .015, torch.zeros_like(y), y); return torch.where(r > 1 - .015, torch.ones_like(y), y)
    if kind == 'jpeg':
        im = Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)); b = io.BytesIO(); im.save(b, 'JPEG', quality=15)
        return torch.from_numpy(np.array(Image.open(b)).astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    if kind == 'rain':
        m = Image.new('L', (W, H), 0); d = ImageDraw.Draw(m); n = int(.08 * H * W / 20)
        for _ in range(n):
            x0, y0 = rng.integers(0, W), rng.integers(0, H); d.line([(x0, y0), (x0 + 3, y0 + 20)], fill=255, width=1)
        m = torch.from_numpy(np.array(m).astype(np.float32) / 255).to(dev)[None, None]
        return (x * (1 - .6 * m) + .8 * .6 * m).clamp(0, 1)
    if kind == 'shadow':
        m = Image.new('L', (W, H), 0); pts = [(int(rng.integers(0, W)), int(rng.integers(0, H))) for _ in range(5)]
        ImageDraw.Draw(m).polygon(pts, fill=255); m = torch.from_numpy(np.array(m).astype(np.float32) / 255).to(dev)[None, None]
        return x * (1 - .5 * m)
    raise ValueError(kind)
CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'fog', 'over_exposure', 'under_exposure', 'low_contrast', 'salt_pepper', 'jpeg', 'rain', 'shadow']

# ------------------------------------------------------------------ inference
@torch.no_grad()
def predict_full(model, x01, nc, amp=True):
    """x01: 1x3xHxW float in [0,1] on device -> probs CxHxW (tiled, non-overlapping, same as training)"""
    H, W = x01.shape[-2:]; xn = (x01 - MEAN.to(x01.device)) / STD.to(x01.device)
    tiles = [xn[..., y:y + TILE, x:x + TILE] for y in range(0, H - TILE + 1, TILE) for x in range(0, W - TILE + 1, TILE)]
    out = torch.zeros(nc, H, W, device=x01.device); k = 0
    for i in range(0, len(tiles), 32):
        b = torch.cat(tiles[i:i + 32])
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and x01.is_cuda):
            p = model(b).float().softmax(1)
        for j in range(p.shape[0]):
            y, x = divmod(k, W // TILE); out[:, y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = p[j]; k += 1
    return out

def warp(x, kind, v, inverse=False, mode='bilinear'):
    """affine perturbation; x: 1xCxHxW. rotation (deg), shift_x/shift_y (px), zoom (factor)"""
    H, W = x.shape[-2:]; th = torch.eye(2, 3, device=x.device)
    if kind == 'rotation':
        a = math.radians(-v if inverse else v); th[:, :2] = torch.tensor([[math.cos(a), -math.sin(a) * H / W], [math.sin(a) * W / H, math.cos(a)]])
    elif kind == 'shift_x': th[0, 2] = (-v if inverse else v) * 2 / W
    elif kind == 'shift_y': th[1, 2] = (-v if inverse else v) * 2 / H
    elif kind == 'zoom': s = v if inverse else 1 / v; th[0, 0] = th[1, 1] = s
    g = F.affine_grid(th[None], x.shape, align_corners=False)
    return F.grid_sample(x, g, mode=mode, padding_mode='zeros', align_corners=False)

# ------------------------------------------------------------------ train one run
def train_run(ds, name, seed, data, dev, epochs, bs, log):
    cfg = CFG[ds]; nc = cfg['nc']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = build(name, nc).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    Xtr, Ytr = data['tr']; n = len(Xtr); steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    Xtr_t = torch.from_numpy(Xtr); Ytr_t = torch.from_numpy(Ytr)
    if dev.type == 'cuda': Xtr_t = Xtr_t.pin_memory(); Ytr_t = Ytr_t.pin_memory()
    mean, std = MEAN.to(dev), STD.to(dev); g = torch.Generator().manual_seed(seed)
    best, best_state, curve, t0 = -1, None, [], time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g)
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            x = Xtr_t[idx].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255; y = Ytr_t[idx].to(dev, non_blocking=True).long()
            # augmentation (GPU): h/v flip p=.5, rot90 p=.5, brightness-contrast p=.3
            f = torch.rand(bs, device=dev) < .5; x[f] = x[f].flip(-1); y[f] = y[f].flip(-1)
            f = torch.rand(bs, device=dev) < .5; x[f] = x[f].flip(-2); y[f] = y[f].flip(-2)
            if random.random() < .5: k = random.randint(1, 3); x = torch.rot90(x, k, (2, 3)); y = torch.rot90(y, k, (1, 2))
            f = torch.rand(bs, device=dev) < .3
            if f.any():
                c = torch.empty(int(f.sum()), 1, 1, 1, device=dev).uniform_(.8, 1.2); b = torch.empty_like(c).uniform_(-.1, .1)
                x[f] = ((x[f] - .5) * c + .5 + b).clamp(0, 1)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        # validation on tiles
        model.eval(); cm = np.zeros((nc, nc), np.int64); Xv, Yv = data['va']
        with torch.no_grad():
            for i in range(0, len(Xv), 64):
                x = torch.from_numpy(Xv[i:i + 64]).to(dev).permute(0, 3, 1, 2).float() / 255
                with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
                    p = model(((x - mean) / std).contiguous(memory_format=torch.channels_last)).argmax(1).cpu().numpy()
                cm += cm_of(p, Yv[i:i + 64], nc)
        m, _ = miou(cm, cfg['exclude']); curve.append(round(m, 4))
        if m > best: best = m; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f'  {ds} {name} s{seed} ep{ep + 1}/{epochs} loss {loss.item():.3f} val {m:.4f} ({time.time() - t0:.0f}s)')
    model.load_state_dict(best_state); model.eval()
    return model, {'best_val_miou': best, 'val_curve': curve, 'train_sec': time.time() - t0}

# ------------------------------------------------------------------ evaluate one run
@torch.no_grad()
def evaluate(ds, model, data, dev, n_rob=60, n_stab=40, save_pred=None):
    cfg = CFG[ds]; nc = cfg['nc']; ex = cfg['exclude']; Xte, Yte = data['te']
    cms, bnd, intr, mor = [], np.zeros(2), np.zeros(2), []
    eb_n, eb_c, eb_a = np.zeros(15), np.zeros(15), np.zeros(15)
    for i in range(len(Xte)):
        x = torch.from_numpy(Xte[i]).to(dev).permute(2, 0, 1)[None].float() / 255
        p = predict_full(model, x, nc); conf, pred = p.max(0); pred_np = pred.cpu().numpy(); gt = Yte[i]
        cms.append(cm_of(pred_np, gt, nc))
        valid = (~np.isin(gt, ex) if ex else np.ones_like(gt, bool)) & (gt < nc)
        corr = (pred_np == gt)
        b = boundary_mask(gt) & valid; it = (~boundary_mask(gt)) & valid
        bnd += [corr[b].sum(), b.sum()]; intr += [corr[it].sum(), it.sum()]
        cf = conf.cpu().numpy()[valid]; cc = corr[valid]; bi = np.minimum((cf * 15).astype(int), 14)
        eb_n += np.bincount(bi, minlength=15); eb_c += np.bincount(bi, weights=cf, minlength=15); eb_a += np.bincount(bi, weights=cc, minlength=15)
        mor.append(morans_i((~corr) & valid))
        if save_pred is not None and i < 3: Image.fromarray(pred_np.astype(np.uint8)).save(f'{save_pred}_{i}.png')
    cms = np.stack(cms); m, iou = miou(cms.sum(0), ex)
    tp = np.diag(cms.sum(0)); keep = [c for c in range(nc) if c not in ex]
    ece = float(np.sum(eb_n * np.abs(eb_a / np.maximum(eb_n, 1) - eb_c / np.maximum(eb_n, 1))) / eb_n.sum())
    res = {'miou': m, 'per_class_iou': [round(float(v), 4) for v in iou],
           'mdice': float(np.mean([2 * tp[c] / max(cms.sum(0)[c].sum() + cms.sum(0)[:, c].sum(), 1) for c in keep if cms.sum(0)[c].sum() > 0])),
           'oa': float(sum(tp[c] for c in keep) / max(sum(cms.sum(0)[c].sum() for c in keep), 1)),
           'ece': ece, 'ece_bins': {'n': eb_n.tolist(), 'conf': eb_c.tolist(), 'acc': eb_a.tolist()},
           'boundary_acc': float(bnd[0] / max(bnd[1], 1)), 'interior_acc': float(intr[0] / max(intr[1], 1)),
           'moran_mean': float(np.nanmean(mor)), 'moran_sd': float(np.nanstd(mor))}
    # robustness: fixed subset, same corruption draws for every model (rng seeded per corruption)
    R = list(range(min(n_rob, len(Xte)))); rob = {}
    for kind in ['clean'] + CORRUPTIONS:
        rng = np.random.default_rng(1234 + (CORRUPTIONS.index(kind) if kind != 'clean' else 99)); cm = np.zeros((nc, nc), np.int64)
        for i in R:
            x = torch.from_numpy(Xte[i]).to(dev).permute(2, 0, 1)[None].float() / 255
            if kind != 'clean': x = corrupt(x, kind, rng)
            cm += cm_of(predict_full(model, x, nc).argmax(0).cpu().numpy(), Yte[i], nc)
        rob[kind] = miou(cm, ex)[0]
    res['robustness'] = rob
    res['robust_drop_pct'] = float(100 * np.mean([1 - rob[k] / rob['clean'] for k in CORRUPTIONS]))
    # stability: flip rate under single perturbations, 2 draws per type and image, fixed draws
    rng = np.random.default_rng(777); flips = {k: [] for k in ('rotation', 'shift_x', 'shift_y', 'zoom')}
    for i in range(min(n_stab, len(Xte))):
        x = torch.from_numpy(Xte[i]).to(dev).permute(2, 0, 1)[None].float() / 255
        base = predict_full(model, x, nc).argmax(0).float()[None, None]
        for kind in flips:
            for _ in range(2):
                v = {'rotation': rng.uniform(-5, 5), 'shift_x': rng.uniform(-10, 10), 'shift_y': rng.uniform(-10, 10), 'zoom': rng.uniform(.95, 1.05)}[kind]
                xp = warp(x, kind, v); pp = predict_full(model, xp, nc).argmax(0).float()[None, None]
                back = warp(pp, kind, v, inverse=True, mode='nearest')
                ok = warp(warp(torch.ones_like(base), kind, v), kind, v, inverse=True, mode='nearest') > .5
                flips[kind].append(float(((back != base) & ok).sum() / ok.sum().clamp(min=1)))
    res['flip_rate'] = {k: float(np.mean(v)) for k, v in flips.items()}; res['flip_mean'] = float(np.mean([np.mean(v) for v in flips.values()]))
    return res, cms

def cost(name, nc, dev):
    m = build(name, nc, pretrained=False).eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    try:
        from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(m, torch.randn(1, 3, TILE, TILE)); fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False); gmacs = fl.total() / 1e9
    except Exception as e: gmacs = None
    m = m.to(dev); x = torch.randn(1, 3, TILE, TILE, device=dev); out = {'params_M': params, 'gmacs': gmacs}
    with torch.no_grad():
        for prec in ('fp32', 'fp16'):
            ctx = torch.autocast('cuda', dtype=torch.float16, enabled=(prec == 'fp16' and dev.type == 'cuda'))
            with ctx:
                for _ in range(30): m(x)
                if dev.type == 'cuda': torch.cuda.synchronize()
                ts = []
                for _ in range(200 if dev.type == 'cuda' else 5):
                    t = time.perf_counter(); m(x)
                    if dev.type == 'cuda': torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t)
            out[f'latency_ms_{prec}'] = float(1000 * np.median(ts)); out[f'fps_{prec}'] = float(1 / np.median(ts))
    return out

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--models', default=','.join(ALL_MODELS)); ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--out', default='/kaggle/working/res'); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=16); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--data_dir', default=None)
    ap.add_argument('--inspect', action='store_true'); ap.add_argument('--no_cost', action='store_true'); ap.add_argument('--cost_only', action='store_true')
    a = ap.parse_args(); ds = a.dataset; cfg = CFG[ds]
    dev = torch.device(f'cuda:{a.gpu}' if torch.cuda.is_available() else 'cpu')
    root = get_root(ds, a.data_dir); sp = list_splits(ds, root)
    print('root', root, {k: len(v) for k, v in sp.items()}, flush=True)
    if a.inspect:
        for k, v in sp.items():
            print(k, v[:2])
        ip, lp = sp['train'][0]; im = Image.open(ip); lb = np.array(Image.open(lp))
        print('image', im.size, im.mode, 'label', lb.shape, lb.dtype, 'values', np.unique(lb)[:40]); return
    if a.limit: sp = {k: v[:a.limit] for k, v in sp.items()}
    os.makedirs(a.out, exist_ok=True)
    if a.cost_only:
        for name in a.models.split(','):
            try: json.dump(cost(name, cfg['nc'], dev), open(f'{a.out}/cost_{ds}_{name}.json', 'w')); print('cost', name, flush=True)
            except Exception as e: print('cost failed', name, e, flush=True)
        return
    logf = open(f'{a.out}/log_{ds}_gpu{a.gpu}.txt', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); tr = load_split(ds, sp['train']); va = load_split(ds, sp['val']); te = load_split(ds, sp['test'])
    data = {'tr': tiles_of(*tr, max_bg=.9 if ds == 'sdd' else None), 'va': tiles_of(*va), 'te': te}
    log(f'{ds}: train tiles {len(data["tr"][0])}, val tiles {len(data["va"][0])}, test images {len(te[0])} (loaded in {time.time() - t0:.0f}s)')
    for name in a.models.split(','):
        cpath = f'{a.out}/cost_{ds}_{name}.json'
        if not a.no_cost and not os.path.exists(cpath):
            try: json.dump(cost(name, cfg['nc'], dev), open(cpath, 'w'))
            except Exception as e: log(f'cost failed {name}: {e}')
        for seed in [int(s) for s in a.seeds.split(',')]:
            tag = f'{ds}__{name}__s{seed}'
            if os.path.exists(f'{a.out}/{tag}.json'): log(f'skip {tag}'); continue
            try:
                model, info = train_run(ds, name, seed, data, dev, a.epochs, a.bs, log)
                res, cms = evaluate(ds, model, data, dev, save_pred=f'{a.out}/pred_{tag}' if seed == 0 else None)
                res.update(info); res.update({'dataset': ds, 'model': name, 'seed': seed})
                np.save(f'{a.out}/{tag}_cms.npy', cms.astype(np.int32))
                json.dump(res, open(f'{a.out}/{tag}.json', 'w'))
                log(f'DONE {tag} mIoU {res["miou"]:.4f} ece {res["ece"]:.4f} drop {res["robust_drop_pct"]:.1f}% flip {100 * res["flip_mean"]:.2f}% ({info["train_sec"] / 60:.1f} min)')
                del model; torch.cuda.empty_cache()
            except Exception as e:
                import traceback; log(f'FAILED {tag}: {e}\n{traceback.format_exc()}')

if __name__ == '__main__':
    main()
