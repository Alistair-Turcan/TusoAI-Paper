"""Locked shared fusion rule. No benchmark, feature-name or outcome argument.

Inputs are the existing packaged predictor features, not raw sequences.
Upstream predictor banks/normalizations still differ between applications.
"""
import numpy as np

SHRINKAGE = 50.
MIN_SINGLES = 30
MIN_LOCAL = 2
NUMERIC_TOL = 1e-12


def _weights(X, reference=None):
    p = X.shape[1]
    if len(X) < MIN_LOCAL:
        return np.zeros(p), np.eye(p)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.atleast_2d(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    constant = np.ptp(X, axis=0) == 0
    C[constant, :] = 0.
    C[:, constant] = 0.
    np.fill_diagonal(C, 1.)
    ev, vv = np.linalg.eigh(C)
    leading = np.abs(ev-ev[-1]) <= NUMERIC_TOL*max(1., abs(ev[-1]))
    if leading.sum() > 1:
        Q = vv[:, leading]
        anchor = np.ones(p) if reference is None else reference
        v = Q@(Q.T@anchor)
        if np.linalg.norm(v) <= NUMERIC_TOL:
            return np.zeros(p), C
        v /= np.linalg.norm(v)
    else:
        v = vv[:, -1]
    orientation = v.sum()
    if abs(orientation) <= NUMERIC_TOL:
        orientation = 0. if reference is None else float(v@reference)
    if abs(orientation) <= NUMERIC_TOL:
        return np.zeros(p), C
    v = v if orientation >= 0 else -v
    q = X@v
    sq = np.std(q)
    w = np.array([np.corrcoef(X[:, j], q)[0, 1]
                  if np.std(X[:, j]) > NUMERIC_TOL and sq > NUMERIC_TOL else 0.
                  for j in range(p)])
    return w, C


def score(features, groups, mutation_counts):
    """Score one unlabeled reference collection with one universal rule.

    features: float matrix (variants × available predictor tracks).
    groups: natural gene/protein/assay partition, not a task selector.
    mutation_counts: number of amino-acid changes for each variant.
    Weights adapt to this supplied collection; this is not batch-invariant
    fixed-model inference. No named feature receives a hand-set coefficient.
    """
    X = np.array(features, dtype=np.float64, copy=True)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Expected a nonempty 2D feature matrix")
    group = np.asarray(groups)
    raw_k = np.asarray(mutation_counts)
    if raw_k.shape != (len(X),) or group.shape != (len(X),):
        raise ValueError("Group/count shape mismatch")
    if not np.isfinite(raw_k).all() or (raw_k < 1).any() or (raw_k != np.floor(raw_k)).any():
        raise ValueError("Mutation counts must be positive integers")
    k = raw_k.astype(np.int64)
    X[~np.isfinite(X)] = 0.
    _, codes = np.unique(group, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    indices = np.split(order, np.flatnonzero(np.diff(codes[order]))+1)
    fitting = np.zeros(len(X), dtype=bool)
    for idx in indices:
        single = k[idx] == 1
        fitting[idx[single] if single.sum() >= MIN_SINGLES else idx] = True
    global_consensus, C = _weights(X[fitting])
    if X.shape[1] > 1:
        off = np.abs(C.copy())
        np.fill_diagonal(off, 0.)
        global_prior = global_consensus*(1-off.max(axis=1))
    else:
        global_prior = global_consensus
    result = np.empty(len(X))
    for idx in indices:
        n = len(idx)
        if n < MIN_LOCAL:
            w = global_prior
        else:
            single = k[idx] == 1
            fit = idx[single] if single.sum() >= MIN_SINGLES else idx
            local, _ = _weights(X[fit], reference=global_consensus)
            lam = n/(n+SHRINKAGE)
            w = lam*local+(1-lam)*global_prior
        result[idx] = sum(w[j]*X[idx, j] for j in range(X.shape[1]))/k[idx]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite fusion result")
    return result
