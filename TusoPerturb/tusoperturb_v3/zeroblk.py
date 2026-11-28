"""zeroblk -- remove one or more named blocks of the published 8700-D feature space.

WHY THIS MODULE EXISTS
----------------------
The ablation study needs to answer "what does this gene-embedding source
contribute?" for the nine blocks that make up the published feature matrix
(`tusoperturb.heads.FEATURE_BLOCKS`). Those columns are produced inside
`build_features`, which is frozen, so the only legal way to remove one is a
`feature_hook` that acts on the matrix after it is built.

WHY ZEROING IS AN EXACT REMOVAL, NOT AN APPROXIMATION
-----------------------------------------------------
Deleting the columns would change the width and silently shift every span in
`embblock.extra_gains`, which are declared relative to `heads.WIDTH`. Zeroing
keeps the geometry and is exactly equivalent to deletion for every arm of the
head:

  * scaler: `RobustScaler(quantile_range=(25,75))` is fitted per column. A
    constant-zero column has median 0 and IQR 0; sklearn's
    `_handle_zeros_in_scale` replaces a zero scale with 1.0, so the column
    transforms to exactly 0.0 and never produces a NaN or an inf.
    `StandardScaler` is guarded the same way in `predictor._apply_scaler`, and
    `scaler='none'` is trivially fine.
  * ridge: a column that is identically zero contributes nothing to X'X or X'y,
    so its coefficient is 0 and the fit equals the fit on the reduced matrix.
  * kNN: euclidean squared distance gains 0 per zeroed column; cosine gains 0 in
    both the inner product and both norms. Neighbour ranks and weights are
    therefore identical to the reduced matrix.
  * binary arm: same, it is a ridge on the same design.

`_apply_emb_weight` multiplies the trailing `EMB_COLS` (=96, coess64+coess32)
after scaling; zeroing those columns makes that multiplier a no-op, which is the
intended semantics of "remove the co-essentiality source".

STACKING
--------
This module declares `feature_hook` ONLY. It deliberately does not define
`predict` (postcal owns that) or `extra_gains` (embblock owns that), so
`tv3core.install` accepts `module = ["zeroblk", "embblock", "postcal"]`. Hooks
chain in module order, so zeroblk must be listed FIRST: it addresses columns of
the published space by absolute index, which is only unambiguous before
embblock appends its own columns.

`FEATURE_SIG` is part of `Candidate.feature_sig()`, so two candidates that zero
different blocks never share a cached feature matrix.

PARAMS
------
    blocks   list[str] -- names from `heads.FEATURE_BLOCKS`. Required, non-empty.
    strict   bool (default True) -- raise on an unknown block name rather than
             silently ablating nothing, which would score as a null result that
             looks like a real measurement.
"""
from __future__ import annotations

import numpy as np

AXIS = "embedding"
FEATURE_SIG = "zeroblk_v1"


def _blocks(ctx) -> list:
    p = ctx.get("params", {}) or {}
    names = p.get("blocks")
    if isinstance(names, str):
        names = [names]
    names = list(names or [])
    if not names:
        raise ValueError("zeroblk: params['blocks'] is empty; a candidate that "
                         "ablates nothing must simply omit this module")
    return names


def _spans(names, strict=True):
    from tusoperturb.heads import FEATURE_BLOCKS
    out = []
    for n in names:
        if n not in FEATURE_BLOCKS:
            if strict:
                raise ValueError(
                    f"zeroblk: unknown block {n!r}; known = "
                    f"{sorted(FEATURE_BLOCKS)}")
            continue
        out.append((n, *FEATURE_BLOCKS[n]))
    return out


def setup(ctx) -> None:
    p = ctx.get("params", {}) or {}
    ctx["zb_spans"] = _spans(_blocks(ctx), bool(p.get("strict", True)))


def feature_hook(E, offsets, perts, donor_id, ctx):
    p = ctx.get("params", {}) or {}
    spans = ctx.get("zb_spans")
    if spans is None:
        spans = _spans(_blocks(ctx), bool(p.get("strict", True)))
        ctx["zb_spans"] = spans

    from tusoperturb.heads import WIDTH
    if E.shape[1] < WIDTH:
        raise AssertionError(f"zeroblk: feature width {E.shape[1]} < published {WIDTH}")

    E = np.array(E, dtype=np.float32, copy=True)
    n_zeroed = 0
    for _, lo, hi in spans:
        E[:, lo:hi] = 0.0
        n_zeroed += hi - lo
    ctx["_zeroblk"] = dict(blocks=[n for n, _, _ in spans], n_cols=int(n_zeroed),
                           width=int(E.shape[1]))
    return E, offsets
