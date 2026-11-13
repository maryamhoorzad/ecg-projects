import numpy as np
from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix
from shared.data import CLASS_NAMES


def decisions(p):
    """Probabilities (N, 3) -> chosen class (N,)."""
    return np.argmax(p, axis=1)


def per_class_auroc(y, p):
    """AUROC of each class vs. the rest."""
    return {name: roc_auc_score(y == k, p[:, k])
            for k, name in enumerate(CLASS_NAMES)}


def per_class_recall(y, p):
    """Recall (sensitivity) of each class."""
    r = recall_score(y, decisions(p), labels=[0, 1, 2], average=None)
    return dict(zip(CLASS_NAMES, r))


def summary(y, p):
    """Print per-class AUROC and recall + confusion matrix."""
    auc, rec = per_class_auroc(y, p), per_class_recall(y, p)
    for name in CLASS_NAMES:
        print(f'{name:12} AUROC {auc[name]:.3f}   recall {rec[name]:.3f}')
    print('confusion matrix (rows = true, cols = predicted):')
    print(confusion_matrix(y, decisions(p), labels=[0, 1, 2]))