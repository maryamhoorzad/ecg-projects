from shared.data import INFERIOR, ANTERIOR, label_of


def label_uncertain(codes, low=50):
    """Label for ECGs whose diagnosis is likely but not certain (likelihood low..99).
    Returns 0 normal, 1 inferior MI, 2 anterior MI, or None (not in this set)."""
    if label_of(codes) is not None:                       # already in the 100% set
        return None
    if any(p == 100 for c, p in codes.items() if c in INFERIOR | ANTERIOR):
        return None                                       # certain MI but dropped (both walls)
    likely = {c for c, p in codes.items() if low <= p < 100}
    inf, ant = likely & INFERIOR, likely & ANTERIOR
    if inf and ant:
        return None
    if inf:
        return 1
    if ant:
        return 2
    if 'NORM' in likely:
        return 0
    return None