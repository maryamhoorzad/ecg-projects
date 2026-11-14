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
    X2 [:, idx, :] = 0
    return X2

def replace_with_normal(X, leads, X_normal, seed=0):
    """Copy of X where `leads` are copied from random normal ECGs."""
    rng = np.random.default_rng(seed)
    X2 = X.copy()
    idx = [LEADS.index(name) for name in leads]
    donors = rng.integers(0, len(X_normal), size=len(X))
    for i, donor_idx in enumerate(donors):
        X2[i, idx, :] = X_normal[donor_idx, idx, :]
    return X2


#////////////////////// First version of occlusion_drop, which only uses zeros to hide leads. 
# The new version below is more flexible and can use normal ECGs to replace the hidden leads.

# def occlusion_drop(model, X, y, cls, leads, device):
#     """Average drop in P(true class) when `leads` are hidden.
#     Uses only the ECGs whose true class is `cls`."""
#     Xc = X[y == cls]
#     p_before = predict(model, Xc, device)[:, cls]
#     p_after = predict(model, occlude(Xc, leads), device)[:, cls]
#     return  np.mean(p_before - p_after)

def occlusion_drop(model, X, y, cls, leads, device, X_normal=None):
    """Average drop in P(true class) when `leads` are hidden.
    X_normal=None -> zeros; otherwise -> leads copied from normal ECGs."""
    Xc = X[y == cls]
    if X_normal is None:
        X_hidden = occlude(Xc, leads)
    else:
        X_hidden = replace_with_normal(Xc, leads, X_normal)
    p_before = predict(model, Xc, device)[:, cls]
    p_after = predict(model, X_hidden, device)[:, cls]
    return float(np.mean(p_before - p_after))