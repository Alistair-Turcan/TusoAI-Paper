from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["boot", "load_spec", "Model", "restore", "installed",
           "resolved_heads", "head_diff", "published_heads"]


_BASE: Dict[str, Any] = {}
_STATE: Dict[str, Any] = {"installed": None}


def boot() -> Dict[str, Any]:


    if _BASE:
        return _BASE
    import tusoperturb
    from tusoperturb import api, feature_builder as fb, heads as H, predictor as P

    _BASE.update(
        tp=tusoperturb, fb=fb, api=api, H=H, P=P,
        build_features=fb.build_features,
        head_predict=P.head_predict,
        head_configs=copy.deepcopy(H.HEAD_CONFIGS),
        version=getattr(tusoperturb, "__version__", "unknown"),
    )
    from . import tv3core_shim as _shim
    _shim._BASE = _BASE
    sys.modules.setdefault("tv3core", _shim)
    return _BASE


def load_spec(path: str | Path) -> dict:

    spec = json.loads(Path(path).read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: spec must be a JSON object")
    axis = spec.get("axis")
    if axis not in ("model", "embedding", None):
        raise ValueError(f"{path}: axis must be 'model' or 'embedding', got {axis!r}")
    return spec


def published_heads() -> Dict[str, Any]:

    return dict(boot()["head_configs"])


class Model:


    def __init__(self, spec: dict):
        boot()
        self.spec = spec
        self.id = spec.get("id", "unnamed")

        names = spec.get("module") or []
        if isinstance(names, str):
            names = [names]
        self.module_names: List[str] = list(names)
        self.modules = [importlib.import_module(f"{__package__}.{n}")
                        for n in self.module_names]
        for n, m in zip(self.module_names, self.modules):
            if hasattr(m, "extra_gains"):
                raise NotImplementedError(
                    f"{self.id}: module {n!r} declares extra_gains(); this "
                    "repository ships no column-appending module and does not "
                    "implement the gain-span bookkeeping it requires")

        self.params: dict = spec.get("params", {}) or {}

        self.mparams = {n: (self.params.get(n, {}) if len(self.modules) > 1
                            else self.params)
                        for n in self.module_names}
        self.ctxs = {n: dict(params=self.mparams[n], spec=spec, cache={})
                     for n in self.module_names}

        pred = [n for n, m in zip(self.module_names, self.modules)
                if hasattr(m, "predict")]
        if len(pred) > 1:
            raise ValueError(f"{self.id}: {len(pred)} modules define predict() "
                             f"({', '.join(pred)}); only one can be installed")

        self.axis = spec.get("axis") or (getattr(self.modules[0], "AXIS", None)
                                         if self.modules else None)
        if self.axis not in ("embedding", "model"):
            raise ValueError(f"{self.id}: axis must be 'embedding' or 'model', "
                             f"got {self.axis!r}")


    def head(self, slot: str):

        H = _BASE["H"]
        base = _BASE["head_configs"][slot]
        which = "hit" if slot == H.HIT_SLOT else "shared"
        over: dict = {}
        for name, mod in zip(self.module_names, self.modules):
            if hasattr(mod, "head_overrides"):
                over.update(mod.head_overrides(self.ctxs[name]).get(which, {}))
        over.update(self.spec.get("heads", {}).get(which, {}))
        over.update(self.spec.get("heads", {}).get(slot, {}))
        if not over:
            return base
        known = {f.name for f in dataclasses.fields(base)}
        for k in over:
            if k not in known:
                raise ValueError(f"{self.id}: unknown HeadConfig field {k!r}")
        return dataclasses.replace(base, **{
            k: (tuple(v) if isinstance(v, list) else v) for k, v in over.items()})

    def heads(self) -> Dict[str, Any]:

        return {s: self.head(s) for s in _BASE["head_configs"]}

    def head_diff(self) -> Dict[str, Dict[str, Any]]:

        out: Dict[str, Dict[str, Any]] = {}
        for slot, pub in _BASE["head_configs"].items():
            new = self.head(slot)
            d = {f.name: (getattr(pub, f.name), getattr(new, f.name))
                 for f in dataclasses.fields(pub)
                 if getattr(pub, f.name) != getattr(new, f.name)}
            if d:
                out[slot] = d
        return out


    def install(self) -> "Model":

        B = boot()
        fb, api, P, H = B["fb"], B["api"], B["P"], B["H"]
        base_bf = B["build_features"]

        hooks = [(getattr(m, "feature_hook"), self.ctxs[n])
                 for n, m in zip(self.module_names, self.modules)
                 if hasattr(m, "feature_hook")]
        if hooks:
            def build_features(perts, donor_id):
                E, offsets, stats = base_bf(perts, donor_id)
                for hook, hctx in hooks:
                    E, offsets = hook(E, dict(offsets), list(perts),
                                      str(donor_id), hctx)
                    E = np.ascontiguousarray(E, dtype=np.float32)
                return E, offsets, stats
            fb.build_features = build_features
            api.build_features = build_features

        pmods = [(n, m) for n, m in zip(self.module_names, self.modules)
                 if hasattr(m, "predict")]
        if pmods:
            pname, pmod = pmods[0]
            pctx = self.ctxs[pname]

            def head_predict(E_full, train_idx, Y_train, cfg, test_idx=None):
                return pmod.predict(E_full, train_idx, Y_train, cfg,
                                    test_idx, pctx)

            head_predict._base = B["head_predict"]
            P.head_predict = head_predict
            api.head_predict = head_predict
            sys.modules["tusoperturb"].head_predict = head_predict


        for slot in list(H.HEAD_CONFIGS):
            H.HEAD_CONFIGS[slot] = self.head(slot)
        for name, mod in zip(self.module_names, self.modules):
            if hasattr(mod, "setup"):
                mod.setup(self.ctxs[name])

        _STATE["installed"] = self
        return self


    def predict(self, E_full, train_idx, Y_train, slot: str,
                test_idx: Optional[Sequence[int]] = None):


        if _STATE["installed"] is not self:
            raise RuntimeError(f"{self.id}: call install() before predict()")
        H = _BASE["H"]
        if slot not in H.HEAD_CONFIGS:
            raise KeyError(f"unknown slot {slot!r}; "
                           f"known = {sorted(H.HEAD_CONFIGS)}")
        cfg = H.HEAD_CONFIGS[slot]
        hp = sys.modules["tusoperturb"].head_predict
        return hp(E_full, train_idx, Y_train, cfg, test_idx)

    def summary(self) -> dict:

        return {
            "id": self.id,
            "axis": self.axis,
            "modules": list(self.module_names),
            "module_params": {n: self.mparams[n] for n in self.module_names},
            "params_nesting": ("flat" if len(self.modules) <= 1 else "by-module"),
            "head_diff_vs_published": {
                slot: {k: [_j(a), _j(b)] for k, (a, b) in d.items()}
                for slot, d in self.head_diff().items()},
        }


def _j(v):

    return list(v) if isinstance(v, tuple) else v


def restore() -> None:

    if not _BASE:
        return
    fb, api, P, H = _BASE["fb"], _BASE["api"], _BASE["P"], _BASE["H"]
    fb.build_features = _BASE["build_features"]
    api.build_features = _BASE["build_features"]
    P.head_predict = _BASE["head_predict"]
    api.head_predict = _BASE["head_predict"]
    sys.modules["tusoperturb"].head_predict = _BASE["head_predict"]
    for slot, cfg in _BASE["head_configs"].items():
        H.HEAD_CONFIGS[slot] = cfg
    _STATE["installed"] = None


@contextmanager
def installed(spec: dict):

    m = Model(spec).install()
    try:
        yield m
    finally:
        restore()


def resolved_heads(spec: dict) -> Dict[str, Any]:

    return Model(spec).heads()


def head_diff(spec: dict) -> Dict[str, Dict[str, Any]]:

    return Model(spec).head_diff()
