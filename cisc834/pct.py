import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score
from shared.train import class_weights, predict


def get_logits(model, X, device, batch_size=256):
    """Raw scores (before softmax) of a model, shape (N, 3)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            out.append(model(xb).cpu())
    return torch.cat(out)


def pct_loss(out, yb, z_old, cw, mode, alpha=1.0, beta=5.0, lam=1.0):
    """Loss for one batch. mode: 'none', 'naive', 'naive2' or 'fd'."""
    ce = F.cross_entropy(out, yb, weight=cw, reduction='none')    # one value per ECG
    if mode == 'none':
        return ce.mean()
    old_right = (z_old.argmax(dim=1) == yb).float()               # 1 if old model was right
    w = alpha + beta * old_right                                   
    if mode == 'naive':                      # used in the first runs: weight alpha + beta = 6x
        return (w * ce).mean()
    if mode == 'naive2':                     # paper's naive baseline (Yan et al. Eq. 6): CE + lam * CE on old-right = (1 + lam)x
        return ((1.0 + lam * old_right) * ce).mean()
    dist = 0.5 * ((out - z_old) ** 2).sum(dim=1)                   # logit distance per ECG
    fd = (w * dist).mean()     
    return ce.mean() + lam * fd


def train_pct(model, X_tr, y_tr, z_old_tr, X_val, y_val, device, mode,
              epochs=30, lr=1e-3, batch_size=64, **kw):
    """Same as shared.train.train, but with pct_loss and the old model's logits."""
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr), z_old_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    cw = class_weights(y_tr).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_auc, best_state, history = 0.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb, zb in loader:
            xb, yb, zb = xb.to(device), yb.to(device), zb.to(device)
            opt.zero_grad()
            loss = pct_loss(model(xb), yb, zb, cw, mode, **kw)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        p_val = predict(model, X_val, device, batch_size=batch_size)
        auc = roc_auc_score(y_val, p_val, multi_class='ovr', average='macro')
        history.append({'epoch': epoch, 'loss': total / len(X_tr), 'val_auc': auc})
        if auc > best_auc:
            best_auc, best_state = auc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history