import numpy as np
from shared.train import predict

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
         'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
GROUPS = {'inferior': ['II', 'III', 'aVF'],
          'anterior': ['V1', 'V2', 'V3', 'V4'],
          'lateral':  ['I', 'aVL', 'V5', 'V6']}


def occlude(X, leads):
    """Copy of X with the given leads set to zero (flat line)."""
    X2 = X.copy()
    idx = [LEADS.index(name) for name in leads]
    X2 = X2 [:, idx, :] = 0
    return X2


def occlusion_drop(model, X, y, cls, leads, device):
    """Average drop in P(true class) when `leads` are hidden.
    Uses only the ECGs whose true class is `cls`."""
    Xc = X[y == cls]
    p_before = predict(model, Xc, device)[:, cls]
    p_after = predict(model, occlude(Xc, leads), device)[:, cls]
    return  np.mean(p_before - p_after)