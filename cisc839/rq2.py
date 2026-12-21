"""Final analysis helpers (RQ1 on all seeds, RQ2 on distorted images)."""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from cisc839.image_data import find_pngs
from cisc839.lead_regions import lead_regions

SIZE = (512, 396)        # (width, height) the image models were trained on
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
         'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'II_strip']
GROUPS = {'inferior': ['II', 'III', 'aVF', 'II_strip'],
          'anterior': ['V1', 'V2', 'V3', 'V4'],
          'lateral':  ['I', 'aVL', 'V5', 'V6']}
EXPECTED = {1: 'inferior', 2: 'anterior'}     # class label -> expected lead group
UNIFORM = 4 / 13                              # share of a 4-region group if heat were even


def load_level(df, img_root):
    """Images of df's ECGs from one folder.
    -> X (N, 1, 396, 512) uint8, y (N,), json paths, original sizes (w, h)."""
    lookup = find_pngs(img_root)
    X, jsons, sizes = [], [], []
    for path in df['filename_lr']:
        png = lookup[os.path.basename(path)]
        im = Image.open(png).convert('L')
        sizes.append(im.size)
        jsons.append(png[:-4] + '.json')
        X.append(np.asarray(im.resize(SIZE, Image.LANCZOS))[None])
    return np.stack(X), df['label'].to_numpy(), jsons, sizes


def regions(json_path, orig_size):
    """Lead regions (x0, x1, y0, y1) in model-input pixels, for any original image size."""
    w, h = orig_size
    sx, sy = SIZE[0] / w, SIZE[1] / h
    out = {}
    for name, (x0, x1, y0, y1) in lead_regions(json_path, scale=1.0).items():
        xa, xb = sorted((int(round(x0 * sx)), int(round(x1 * sx))))
        ya, yb = sorted((int(round(y0 * sy)), int(round(y1 * sy))))
        xa, ya = max(xa, 0), max(ya, 0)
        xb, yb = min(max(xb, xa + 1), SIZE[0]), min(max(yb, ya + 1), SIZE[1])
        out[name] = (xa, xb, ya, yb)
    return out


def lead_shares(cam, X, targets, jsons, sizes, device, batch=16):
    """Grad-CAM heat share of each lead region (shares add up to 1) + group sums."""
    rows = []
    for b in range(0, len(X), batch):
        heats = cam(torch.from_numpy(X[b:b + batch]).to(device),
                    torch.tensor(np.array(targets[b:b + batch]), dtype=torch.long, device=device))
        for j, h in enumerate(heats):
            reg = regions(jsons[b + j], sizes[b + j])
            m = {k: float(h[y0:y1, x0:x1].mean()) for k, (x0, x1, y0, y1) in reg.items()}
            tot = sum(m.values()) + 1e-12
            rows.append({k: m[k] / tot for k in LEADS})
    df = pd.DataFrame(rows, columns=LEADS)
    for g, leads in GROUPS.items():
        df[g] = df[leads].sum(axis=1)
    return df


def boot_ci(values, n=2000, seed=0):
    """95% percentile bootstrap CI of the mean (resampling ECGs)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def per_ecg_drop(model, Xc, cls, leads, X_normal, device, seed=0):
    """Drop in P(cls) for each ECG when `leads` are replaced with a normal ECG's leads."""
    from cisc839.occlusion import replace_with_normal
    from shared.train import predict
    before = predict(model, Xc, device)[:, cls]
    after = predict(model, replace_with_normal(Xc, leads, X_normal, seed=seed), device)[:, cls]
    return before - after


def random_group_drop(model, Xc, cls, X_normal, device, size=4, n=20, seed=0):
    """Baseline: mean drop when `size` random leads are replaced (n random groups)."""
    from cisc839.occlusion import LEADS
    rng = np.random.default_rng(seed)
    drops = [per_ecg_drop(model, Xc, cls, list(rng.choice(LEADS, size, replace=False)),
                          X_normal, device, seed=k).mean() for k in range(n)]
    return float(np.mean(drops)), float(np.std(drops))
