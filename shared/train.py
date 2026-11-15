import copy
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score


def set_seed(seed):
    """Same seed -> same random choices -> reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(X, y, batch_size=64, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def class_weights(y, n_classes=3):
    """Rare classes get bigger weights."""
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32)


def predict(model, X, device, batch_size=256):
    """Return probabilities (N, 3)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in make_loader(X, np.zeros(len(X), dtype=np.int64), batch_size):
            probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu())
    return torch.cat(probs).numpy()


def train(model, X_tr, y_tr, X_val, y_val, device,
          epochs=30, lr=1e-3, batch_size=64):
    loader = make_loader(X_tr, y_tr, batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_tr).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_auc, best_state, history = 0.0, None, []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # TODO: the 5 learning steps
            # 1. clear old gradients   -> a method of optimizer
            optimizer.zero_grad()
            # 2. predict               -> out = ...
            out = model(xb)
            # 3. measure error         -> loss = loss_fn(?, ?)
            loss = loss_fn(out, yb)
            # 4. backward              -> a method of loss
            loss.backward()
            # 5. update weights        -> a method of optimizer
            optimizer.step()
            total += loss.item() * len(xb)

        p_val = predict(model, X_val, device, batch_size=batch_size)
        auc = roc_auc_score(y_val, p_val, multi_class='ovr', average='macro')
        history.append({'epoch': epoch, 'loss': total / len(X_tr), 'val_auc': auc})
        print(f'epoch {epoch:2d}  loss {total / len(X_tr):.3f}  val AUROC {auc:.3f}')
        if auc > best_auc:
            best_auc, best_state = auc, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history