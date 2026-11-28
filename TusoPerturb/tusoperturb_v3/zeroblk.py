"""Zero named feature blocks without changing the feature matrix shape."""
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
