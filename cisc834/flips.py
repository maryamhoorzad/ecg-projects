import numpy as np


def nfr(y, old_pred, new_pred):
    """Negative flip rate: share of samples the OLD model got right
    and the NEW model gets wrong."""
    return np.mean((old_pred == y) & (new_pred != y))

def pfr(y, old_pred, new_pred):
    """Positive flip rate: share of samples the OLD model got wrong
    and the NEW model gets right."""
    return np.mean((old_pred != y) & (new_pred == y))


def relative_nfr(y, old_pred, new_pred):
    """NFR divided by its expected value if old and new errors were
    independent: (1 - ER_old) * ER_new  (Yan et al., 2021)."""
    er_old = np.mean(old_pred != y)
    er_new = np.mean(new_pred != y)
    return nfr(y, old_pred, new_pred) / ((1 - er_old) * er_new)


def per_class_nfr(y, old_pred, new_pred, n_classes=3):
    """NFR inside each true class (normal, inferior, anterior)."""
    return [nfr(y[y == k], old_pred[y == k], new_pred[y == k])
            for k in range(n_classes)]

def flip_types(y, old_pred, new_pred):
    """Count negative flips by type: missed MI, wrong location, false alarm."""
    y, old_pred, new_pred = map(np.asarray, (y, old_pred, new_pred))
    neg = (old_pred == y) & (new_pred != y)        # negative flips

    missed   = neg & (y > 0) & (new_pred == 0)  #true class is MI, new prediction is normal
    wrong    = neg & (y > 0) & (new_pred > 0)   #true class is MI, new prediction is the other MI
    false_al = neg & (y == 0)   #true class is normal

    return {'missed_mi': int(missed.sum()),
            'wrong_location': int(wrong.sum()),
            'false_alarm': int(false_al.sum())}