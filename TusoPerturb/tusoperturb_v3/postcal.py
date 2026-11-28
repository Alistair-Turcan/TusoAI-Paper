"""postcal -- two slot-scoped corrections applied to a head's own predictions.

WHY THIS MODULE EXISTS
----------------------
At iteration 150 the champion's six sub-parity bars split into two groups that
want opposite things, and neither group is reachable from the head
hyperparameters:

    csb::Pearson(D Ctrl)  0.9399   csb::MSE  0.9543   csb::WR2(D Ctrl)  0.9654
    phdreg::mae  0.9970          phdreg::mae_systema  0.9970

The CellSim group is an *across-gene profile* problem. The head fits one ridge
and one kNN arm for every output gene at once, so a gene whose response the
model systematically over- or under-shoots keeps that bias. The existing global
`shrink` cannot fix it: it multiplies the whole prediction, which is a rank-one
change, while the deficit is a per-gene diagonal.

The phdreg group is a *tail* problem. `mae` loses at 0.9970 while `mae_top100`
wins at 1.0947, i.e. the model is already better than the baseline on the genes
that actually move and worse on the ones that do not. Absolute error over a
near-zero tail is minimised by shrinking small deviations to exactly zero, not
by rescaling them -- the L1-optimal correction is a threshold.

Both corrections are post-hoc functions of the head's own training data, so
they compose: `gcal` and `softthr` proved each side separately, and this module
is the two of them behind one `predict` so a single candidate can carry both.
`tv3core.install` uses only the first module that defines `predict`, so two
separate modules could never be stacked.

STAGE 1 -- `cal`: per-output-gene amplitude
    c_g = <y_g, p_g> / <p_g, p_g>   from CROSS-FITTED training predictions
Cross-fitting matters: in-sample predictions inherit the ridge's own fit and
give c ~ 1 by construction, which measures nothing. Folds are a deterministic
interleave of the training rows, so the coefficient is reproducible.

    kappa      shrink c toward 1 as (c + kappa)/(1 + kappa). kappa -> inf is
               the identity; small kappa trusts the raw per-gene estimate.
    normalize  hold the energy-weighted mean coefficient at 1, which strips the
               global amplitude out of c and leaves a pure profile.
    amp        an explicit global multiplier on the *centred* deviation applied
               after `normalize`.

`amp` is the whole reason `normalize` exists. In smoke, kappa=1 without
normalisation moved Pearson(D Ctrl) 0.9648 -> 0.9996 and MSE 0.9690 -> 0.9994
but dropped WR2(D Ctrl) 0.9692 -> 0.9006, while kappa=0.25 with normalisation
moved WR2 to 1.0362 and Pearson only to 0.9733. Those are two different levers
riding in one number: an un-normalised c carries both a profile and a net
amplitude. Splitting them into `kappa` (profile) and `amp` (amplitude) makes
the Pearson/WR2 frontier a 2-D search instead of a single confounded knob.

Note `amp` is NOT the head's `shrink`. `shrink` scales the prediction toward
zero; `amp` scales it toward the training mean effect. Under
target_shape='residual_pert_mean' that mean is a large shared offset, so
shrink-toward-zero is nearly scale-invariant for across-gene correlation while
shrink-toward-the-mean is not.

STAGE 2 -- `mag`: gain as a function of predicted deviation MAGNITUDE

Added for round 2 after a direct measurement, not a hunch. On HepG2 CSB fold 0
with the round-1 champion, `diag_deg_headroom2.py` fitted the least-squares gain
separately in each decile of |prediction| / per-gene scale and got

    0.676 0.573 0.640 0.631 0.626 0.624 0.642 0.674 0.735 0.826

-- one number per decile, low to high. `cal`'s `amp` is a single scalar and
cannot express that: the bulk of the genes want to be shrunk to about 0.63
while the largest deviations want 0.83. Forcing one value on both is why the
Pearson/WR2 frontier of round 1 was a frontier at all.

Applying the profile above moved the all-genes metrics
    R2(D ctrl)  0.0530 -> 0.0933      MSE  0.008088 -> 0.007947
    R2(D pert)  0.0409 -> 0.0743
and left the DEG-masked metrics alone (R2 -0.4030 -> -0.4020, Pearson 0.4568 ->
0.4546). Those three all-genes components sit at margins 0.875, 0.904 and 0.914,
so this is aimed squarely at them.

It is NOT aimed at the DEG-masked R2, and the same diagnostic is the reason. The
DEG deficit is a per-perturbation LEVEL error on a gene set we cannot identify:
our top-100 by predicted |delta| overlaps the true top-100 by only 8% (p10 = 0%,
chance = 1.1%), the true masked mean delta is +0.045 while we predict -0.003,
and the best per-perturbation rescaling recovers 0.107 of the 0.741 gap while
the remaining 87% needs the intercept. Every mask-free transform tried made it
worse, including a gain fitted on the masked cells (-0.410) and a gain applied
on the TRUE mask (-0.521 at x2). Amplitude was never the problem there.

    mode    'bins' (default) piecewise-constant in |z|, or 'iso' which pools
            adjacent violators so the gain is monotone non-decreasing in |z|.
            'iso' is the regularised version: the raw deciles above are already
            monotone from bin 1 up, so PAVA mostly removes sampling noise.
    nbins   number of quantile bins of |z| taken over the training matrix.
    scale   per-gene scale s_g of the TRUE training deviations ('meanabs'
            default, or 'mad'/'std'). z = |dev| / s_g.
    interp  evaluate the gain by linear interpolation between bin centroids
            rather than as a step. Continuity matters for the stability
            replicates: a step function moves discontinuously when a fold is
            dropped and the bin edges shift.
    kappa   shrink the fitted gain toward 1 as (g + kappa) / (1 + kappa).
    amp     global multiplier on the fitted gain, as in `cal`.

The gain is fitted on CROSS-FITTED training predictions for the same reason
`cal` is: in-sample predictions carry the ridge's own fit and would return a
gain of 1 by construction. When `cal` is also active the fit is done on the
post-`cal` cross-fitted prediction so the two compose in the order they are
applied, and the single OOF pass is shared -- `mag` costs no extra fold refits
when `cal` is on.

STAGE 3 -- `thr`: per-output-gene thresholding at t_g = theta * s_g
    op     'garrote' (default) x*max(0, 1-(t/|x|)^2), 'soft', or 'hard'
    scale  's_g' from Y_train: 'mad' (default), 'meanabs', or 'std'
Garrote is the default because it is continuous in the deviation and leaves
large effects almost untouched, so it buys `mae` without paying much
`mae_top100` -- in smoke, garrote 0.25 moved mae 0.9983 -> 1.0028 at a cost of
0.0023 on mae_top100, and raised `corr` 1.0055 -> 1.0208 as a side effect.

All three stages are independently slot-gated and default to disabled, so a
candidate that configures none is bit-exact with no module at all, and a
candidate that configures only `cal` and `thr` is bit-exact with this file
before `mag` existed (checked against C0185's stored 37-component vector).
Within a slot the order is cal, then mag, then thr: fix the per-gene profile,
then the magnitude profile, then decide what counts as zero.

Everything is computed from `train_idx` / `Y_train` inside the fold the runner
supplies. No test row, no label, no statistic of a held-out block.

PARAMS
------
    cal   dict or None -- keys mode, folds, kappa, clip_lo, clip_hi,
          normalize, amp, blend, center, slots (default slots ['cellsim'])
    mag   dict or None -- keys mode, nbins, scale, interp, kappa, amp, blend,
          clip_lo, clip_hi, folds, center, sub, slots
          (default slots ['cellsim'])
    thr   dict or None -- keys theta, op, scale, center, slots
          (default slots ['perturbhd_reg', 'systema', 'scperturb'])

A stage is off when its dict is absent, when `blend`/`theta` is 0, or when the
live slot is not in its `slots`.
"""
from __future__ import annotations

import numpy as np

AXIS = "model"

_CAL_SLOTS = ("cellsim",)
_MAG_SLOTS = ("cellsim",)
_THR_SLOTS = ("perturbhd_reg", "systema", "scperturb")


def _cal_p(d) -> dict:
    d = d or {}
    return dict(mode=str(d.get("mode", "oof")),
                folds=int(d.get("folds", 3)),
                kappa=float(d.get("kappa", 1.0)),
                clip_lo=float(d.get("clip_lo", 0.0)),
                clip_hi=float(d.get("clip_hi", 3.0)),
                normalize=bool(d.get("normalize", True)),
                amp=float(d.get("amp", 1.0)),
                blend=float(d.get("blend", 1.0)),
                center=str(d.get("center", "auto")),
                slots=tuple(d.get("slots", _CAL_SLOTS)))


def _mag_p(d) -> dict:
    d = d or {}
    return dict(mode=str(d.get("mode", "bins")),
                nbins=int(d.get("nbins", 10)),
                scale=str(d.get("scale", "meanabs")),
                interp=bool(d.get("interp", True)),
                kappa=float(d.get("kappa", 0.0)),
                amp=float(d.get("amp", 1.0)),
                blend=float(d.get("blend", 1.0)),
                clip_lo=float(d.get("clip_lo", 0.0)),
                clip_hi=float(d.get("clip_hi", 3.0)),
                folds=int(d.get("folds", 5)),
                center=str(d.get("center", "auto")),
                sub=int(d.get("sub", 4)),
                slots=tuple(d.get("slots", _MAG_SLOTS)))


def _thr_p(d) -> dict:
    d = d or {}
    return dict(theta=float(d.get("theta", 0.0)),
                op=str(d.get("op", "garrote")),
                scale=str(d.get("scale", "mad")),
                center=str(d.get("center", "auto")),
                slots=tuple(d.get("slots", _THR_SLOTS)))


def _off_p(d) -> dict:
    """`off`: rescale the *shared* offset separately from the deviation.

    For a `residual_pert_mean` slot the head returns
    ``R = pert_mean + shrink * Y_residual``, and CellSimBench scores the change
    from the control centroid, ``R - ctrl_mean``.  `pert_mean` is one constant
    vector shared by every perturbation, so it sets a common level while the
    deviation carries all the perturbation-specific signal.  `cal`, `mag` and
    `thr` all act on the deviation only; nothing in the stack could move the
    shared level.  This stage supplies that one dial:

        out' = alpha * pert_mean + (out - pert_mean)

    `alpha = 1.0` returns `out` untouched, so the stage is a strict no-op both
    when the `off` dict is absent and when it is present at the default.  Only
    training-side quantities are used (`pert_mean` is `Y_train.mean(0)`), so the
    stage adds no transductive dependence.
    """
    d = d or {}
    return dict(alpha=float(d.get("alpha", 1.0)),
                center=str(d.get("center", "auto")),
                slots=tuple(d.get("slots", _MAG_SLOTS)))


def _p(ctx) -> dict:
    p = ctx.get("params", {}) or {}
    cal = _cal_p(p.get("cal")) if p.get("cal") else None
    mag = _mag_p(p.get("mag")) if p.get("mag") else None
    thr = _thr_p(p.get("thr")) if p.get("thr") else None
    off = _off_p(p.get("off")) if p.get("off") else None
    return dict(cal=cal, mag=mag, thr=thr, off=off)


def setup(ctx) -> None:
    ctx["pcp"] = _p(ctx)


def _active(cfg, slots, who) -> bool:
    """Recover the slot by value against the registry `tv3core.install` wrote.

    The head is never told which slot it serves and `run_csb` rebuilds its
    config object per call, so identity resolves nothing. Slots whose configs
    are equal cannot be separated; this refuses rather than acting on a slot it
    was not pointed at.
    """
    import tv3core as C
    HEAD_CONFIGS = C._BASE["H"].HEAD_CONFIGS
    same = [s for s, c in HEAD_CONFIGS.items() if c is cfg or c == cfg]
    if not same:
        raise RuntimeError(f"postcal[{who}]: this HeadConfig matches no live slot")
    if not any(s in slots for s in same):
        return False
    spill = [s for s in same if s not in slots]
    if spill:
        raise RuntimeError(
            f"postcal[{who}]: slots={list(slots)} cannot be separated from "
            f"{spill} -- their head configurations are identical; widen "
            "`slots` to cover them, or give the target slot its own head "
            "override first")
    return True


def _center(cfg, Y, how):
    if how == "auto":
        how = "train_mean" if cfg.target_shape == "residual_pert_mean" else "zero"
    if how == "train_mean":
        return Y.mean(axis=0)
    return np.zeros(Y.shape[1], dtype=np.float32)


def _oof(base, E_full, train_idx, Y_train, cfg, folds):
    tix = np.asarray(train_idx)
    n = len(tix)
    folds = max(2, min(int(folds), n // 8 if n >= 16 else 2))
    grp = np.arange(n) % folds
    P = np.zeros(np.shape(Y_train), dtype=np.float32)
    for f in range(folds):
        va = np.flatnonzero(grp == f)
        tr = np.flatnonzero(grp != f)
        P[va] = base(E_full, tix[tr], Y_train[tr], cfg, tix[va])
    return P


def _coef(Yc, Pc, gp):
    Spp = np.einsum("ij,ij->j", Pc, Pc).astype(np.float64)
    Syp = np.einsum("ij,ij->j", Yc, Pc).astype(np.float64)
    c = np.ones(Spp.shape[0], dtype=np.float64)
    ok = Spp > 1e-12 * max(1.0, float(Spp.max()))
    c[ok] = Syp[ok] / Spp[ok]
    c = (c + gp["kappa"]) / (1.0 + gp["kappa"])
    c = np.clip(c, gp["clip_lo"], gp["clip_hi"])
    if gp["normalize"]:
        m = float((Spp * c).sum() / max(1e-30, float(Spp.sum())))
        if m > 1e-6:
            c = c / m
    c = gp["amp"] * c
    return 1.0 + gp["blend"] * (c - 1.0)


def _scale(Y, kind):
    if kind == "std":
        return Y.std(axis=0)
    if kind == "meanabs":
        return np.abs(Y).mean(axis=0)
    med = np.median(Y, axis=0)
    return np.median(np.abs(Y - med[None, :]), axis=0)


def _pava(y, w):
    """Pool adjacent violators: nearest non-decreasing sequence in weighted L2."""
    blocks: list[list[float]] = []
    for yi, wi in zip(np.asarray(y, float), np.asarray(w, float)):
        blocks.append([float(yi), float(wi), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            wt = w1 + w2
            v = (v1 * w1 + v2 * w2) / wt if wt > 1e-30 else 0.5 * (v1 + v2)
            blocks.append([v, wt, c1 + c2])
    out: list[float] = []
    for v, _, c in blocks:
        out.extend([v] * c)
    return np.asarray(out, dtype=np.float64)


def _mag_scale(devY, kind):
    if kind == "std":
        s = devY.std(axis=0)
    elif kind == "mad":
        med = np.median(devY, axis=0)
        s = np.median(np.abs(devY - med[None, :]), axis=0)
    else:
        s = np.abs(devY).mean(axis=0)
    s = np.asarray(s, dtype=np.float64)
    floor = 1e-6 * max(1.0, float(s.max()))
    return np.where(s > floor, s, floor)


def _mag_fit(devY, devP, s, mp):
    """Least-squares gain per quantile bin of z = |devP| / s, over all genes."""
    z = np.abs(devP) / s[None, :]
    sub = max(1, int(mp["sub"]))
    qs = np.linspace(0.0, 1.0, max(2, int(mp["nbins"])) + 1)[1:-1]
    edges = np.unique(np.quantile(z[::sub].ravel(), qs)) if len(qs) else np.empty(0)
    idx = np.searchsorted(edges, z)
    nb = len(edges) + 1
    g = np.ones(nb, dtype=np.float64)
    wt = np.zeros(nb, dtype=np.float64)
    zc = np.zeros(nb, dtype=np.float64)
    lo = np.concatenate(([0.0], edges))
    hi = np.concatenate((edges, [float(z.max()) if z.size else 1.0]))
    for q in range(nb):
        sel = idx == q
        if not sel.any():
            zc[q] = 0.5 * (lo[q] + hi[q])
            continue
        pv, yv = devP[sel], devY[sel]
        spp = float(np.dot(pv, pv))
        wt[q] = spp
        zc[q] = float(z[sel].mean())
        if spp > 1e-30:
            g[q] = float(np.dot(yv, pv)) / spp
    raw = g.copy()
    if mp["mode"] == "iso":
        g = _pava(g, np.where(wt > 0, wt, 1e-30))
    g = (g + mp["kappa"]) / (1.0 + mp["kappa"])
    g = np.clip(g, mp["clip_lo"], mp["clip_hi"])
    g = mp["amp"] * g
    g = 1.0 + mp["blend"] * (g - 1.0)
    zc = np.maximum.accumulate(zc)
    zc = zc + np.arange(nb) * 1e-12          # strictly increasing for np.interp
    return dict(edges=edges, zc=zc, g=g, raw=raw, wt=wt, interp=bool(mp["interp"]))


def _mag_apply(dev, s, fit):
    z = np.abs(dev) / s[None, :]
    g = (np.interp(z, fit["zc"], fit["g"]) if fit["interp"]
         else fit["g"][np.searchsorted(fit["edges"], z)])
    return dev * g


def _apply_thr(dev, t, op):
    a = np.abs(dev)
    if op == "hard":
        return np.where(a > t[None, :], dev, 0.0)
    if op == "soft":
        return np.sign(dev) * np.maximum(a - t[None, :], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 - (t[None, :] ** 2) / np.where(a > 0, a * a, 1.0)
    return dev * np.maximum(f, 0.0)


def predict(E_full, train_idx, Y_train, cfg, test_idx, ctx):
    import tv3core as C
    pcp = ctx.get("pcp") or _p(ctx)
    base = C._BASE["head_predict"]
    R = base(E_full, train_idx, Y_train, cfg, test_idx)

    cal, mag, thr, off = pcp["cal"], pcp["mag"], pcp["thr"], pcp.get("off")
    do_cal = bool(cal) and cal["blend"] != 0.0 and _active(cfg, cal["slots"], "cal")
    do_mag = bool(mag) and mag["blend"] != 0.0 and _active(cfg, mag["slots"], "mag")
    do_thr = bool(thr) and thr["theta"] != 0.0 and _active(cfg, thr["slots"], "thr")
    do_off = (bool(off) and off["alpha"] != 1.0
              and cfg.target_shape == "residual_pert_mean"
              and _active(cfg, off["slots"], "off"))
    if not (do_cal or do_mag or do_thr or do_off):
        return R

    Y = np.asarray(Y_train, dtype=np.float32)
    # Keep the base predictor's own dtype. The CSB path returns float64 and the
    # regression path float32; forcing float32 here rounded the CellSim
    # predictions before the transform and moved the ratios by 1.2e-09 relative
    # to `gcal`, which is harmless but destroys the bit-exact equivalence that
    # makes this merge checkable.
    out = np.asarray(R)
    P = None
    c = None

    if do_cal:
        P = (_oof(base, E_full, train_idx, Y_train, cfg, cal["folds"])
             if cal["mode"] == "oof"
             else np.asarray(base(E_full, train_idx, Y_train, cfg, train_idx),
                             dtype=np.float32))
        pm = _center(cfg, Y, cal["center"])
        c = _coef(Y - pm[None, :], P - pm[None, :], cal)
        ctx["_postcal_cal"] = dict(c_min=float(c.min()), c_max=float(c.max()),
                                   c_p10=float(np.percentile(c, 10)),
                                   c_p90=float(np.percentile(c, 90)),
                                   c_mean=float(c.mean()),
                                   n_shrunk=int((c < 0.9).sum()))
        out = pm[None, :] + c[None, :].astype(np.float32) * (out - pm[None, :])

    if do_mag:
        # Reuse `cal`'s cross-fitted pass when it is one. `cal` with mode='in'
        # gives in-sample predictions, which would hand `mag` a gain of 1 by
        # construction, so that case refits its own OOF pass.
        if P is None or cal["mode"] != "oof":
            Pm = _oof(base, E_full, train_idx, Y_train, cfg, mag["folds"])
        else:
            Pm = P
        if do_cal:
            # Compose in application order: `mag` must see the signal `cal`
            # will actually have produced, not the raw head output.
            pc = _center(cfg, Y, cal["center"])
            Pm = pc[None, :] + c[None, :].astype(np.float32) * (Pm - pc[None, :])
        pm = _center(cfg, Y, mag["center"])
        devY = np.asarray(Y - pm[None, :], dtype=np.float64)
        devP = np.asarray(Pm - pm[None, :], dtype=np.float64)
        s = _mag_scale(devY, mag["scale"])
        fit = _mag_fit(devY, devP, s, mag)
        del devY, devP
        new = pm[None, :] + _mag_apply(out - pm[None, :], s, fit)
        ctx["_postcal_mag"] = dict(
            nbins=int(len(fit["g"])),
            g=[float(v) for v in fit["g"]],
            g_raw=[float(v) for v in fit["raw"]],
            zc=[float(v) for v in fit["zc"]],
            g_min=float(fit["g"].min()), g_max=float(fit["g"].max()),
            reused_cal_oof=bool(P is not None and cal["mode"] == "oof"),
            frac_abs_change=float(np.abs(new - out).mean()
                                  / max(1e-12, float(np.abs(out).mean()))))
        out = new

    if do_thr:
        pm = _center(cfg, Y, thr["center"])
        t = (thr["theta"] * _scale(Y, thr["scale"])).astype(np.float32)
        dev = out - pm[None, :]
        new = pm[None, :] + _apply_thr(dev, t, thr["op"])
        ctx["_postcal_thr"] = dict(
            t_med=float(np.median(t)),
            frac_zeroed=float((np.abs(new - pm[None, :]) == 0).mean()),
            frac_abs_change=float(np.abs(new - out).mean()
                                  / max(1e-12, float(np.abs(out).mean()))))
        out = new

    if do_off:
        # Last: `cal`/`mag`/`thr` have finished shaping the deviation, so the
        # only thing left to move is the level it sits on.
        pm = _center(cfg, Y, off["center"])
        new = off["alpha"] * pm[None, :] + (out - pm[None, :])
        ctx["_postcal_off"] = dict(
            alpha=float(off["alpha"]),
            pm_absmean=float(np.abs(pm).mean()),
            frac_abs_change=float(np.abs(new - out).mean()
                                  / max(1e-12, float(np.abs(out).mean()))))
        out = new

    return out.astype(R.dtype)
