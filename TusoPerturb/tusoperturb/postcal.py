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
    zc = zc + np.arange(nb) * 1e-12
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


        if P is None or cal["mode"] != "oof":
            Pm = _oof(base, E_full, train_idx, Y_train, cfg, mag["folds"])
        else:
            Pm = P
        if do_cal:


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


        pm = _center(cfg, Y, off["center"])
        new = off["alpha"] * pm[None, :] + (out - pm[None, :])
        ctx["_postcal_off"] = dict(
            alpha=float(off["alpha"]),
            pm_absmean=float(np.abs(pm).mean()),
            frac_abs_change=float(np.abs(new - out).mean()
                                  / max(1e-12, float(np.abs(out).mean()))))
        out = new

    return out.astype(R.dtype)
