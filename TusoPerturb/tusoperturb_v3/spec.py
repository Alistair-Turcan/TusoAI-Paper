"""Spec -> resolved heads + module stack, and in-place installation.

A **spec** is a small JSON object that describes a whole model as a diff against
the published package. The accepted v3 model is 8 lines of JSON
(`configs/final_Y02.json`); each of the 47 ablations is that same object with
one field changed.

Grammar
-------
::

    {
      "id":     "Y02",                  # free-form label
      "axis":   "model",                # "model" | "embedding"; bookkeeping only
      "module": ["postcal"],            # module stack, in application order
      "heads":  {"shared": {...},       # -> the four shared slots
                 "hit":    {...},       # -> the hit slot
                 "<slot>": {...}},      # -> one named slot, highest precedence
      "params": {"cal": {...}}          # module parameters (see nesting rule)
    }

Two rules decide everything and both are easy to get silently wrong, so they are
enforced here rather than documented and hoped for.

**Params nesting.** `params` is *flat* when the stack has exactly one module and
*keyed by module name* when it has two or more. `{"module": ["postcal"],
"params": {"cal": {...}}}` and `{"module": ["zeroblk", "postcal"], "params":
{"zeroblk": {...}, "postcal": {"cal": {...}}}}` are both correct. Writing the
flat form with two modules does not raise: `postcal` would simply find no `cal`
key and fall back to its defaults (3-fold, kappa 1.0, amp 1.0, cellsim only),
which scores as a real measurement of a model nobody meant to run. `Model`
therefore reports the resolved per-module params, and
`scripts/run_ablation_grid.py --dry-run` asserts them for all 47 arms.

**Head precedence.** For each of the five slots, in increasing precedence:

1. the published `HEAD_CONFIGS[slot]` (`SHARED_HEAD` or `HIT_HEAD`)
2. `head_overrides()` from each module in the stack, in stack order
3. `spec["heads"]["shared"]` for the four shared slots, `spec["heads"]["hit"]`
   for `perturbhd_hit`
4. `spec["heads"][slot]` for that one slot

An unknown `HeadConfig` field name raises rather than being ignored, so a typo
cannot masquerade as a null result. `heads.shared` structurally cannot reach the
hit slot and vice versa.

Relation to the run harness
---------------------------
This module reproduces the resolution and installation semantics of the harness
that produced `ablations_v3/`, restricted to the hooks the two shipped modules
actually use (`setup`, `feature_hook`, `predict`). Three harness behaviours are
deliberately absent because they are infrastructure, not model:

* a feature-matrix LRU cache keyed on the module stack (speed only);
* a leak-audit context around the feature path (assertion only);
* an `extra_gains` hook for modules that *append* feature columns. No module in
  this repository appends columns, so the published `_apply_emb_weight` applies
  unchanged; a module declaring `extra_gains` is rejected instead of being
  silently mis-weighted.

The benchmark harness additionally chunks the kNN distance computation at 48
rows to bound peak memory, and verifies that chunking is bit-identical to the
unchunked path on every boot. That patch is a property of the runner, not of the
model, and is not needed here.
"""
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

# Filled by boot(): everything install() overwrites, plus the module objects.
_BASE: Dict[str, Any] = {}
_STATE: Dict[str, Any] = {"installed": None}


# --------------------------------------------------------------------- boot
def boot() -> Dict[str, Any]:
    """Import the vendored package and snapshot every object `install()` patches.

    Idempotent. Also registers `tusoperturb_v3.tv3core_shim` under the top-level
    name `tv3core` so the byte-identical `postcal.py` can find the published
    head and the live slot registry (see that module's docstring).
    """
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
    """Read a spec from JSON and check the parts that must be present."""
    spec = json.loads(Path(path).read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: spec must be a JSON object")
    axis = spec.get("axis")
    if axis not in ("model", "embedding", None):
        raise ValueError(f"{path}: axis must be 'model' or 'embedding', got {axis!r}")
    return spec


def published_heads() -> Dict[str, Any]:
    """The five published slot configurations, before any spec is applied."""
    return dict(boot()["head_configs"])


# -------------------------------------------------------------------- model
class Model:
    """One resolved spec: a module stack plus five slot configurations."""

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
        # THE NESTING RULE: flat iff exactly one module.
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

    # ---- head resolution -------------------------------------------------
    def head(self, slot: str):
        """The `HeadConfig` for one slot after module and spec overrides."""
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
        """Resolved `HeadConfig` for all five slots."""
        return {s: self.head(s) for s in _BASE["head_configs"]}

    def head_diff(self) -> Dict[str, Dict[str, Any]]:
        """Per slot, the fields that differ from the published configuration."""
        out: Dict[str, Dict[str, Any]] = {}
        for slot, pub in _BASE["head_configs"].items():
            new = self.head(slot)
            d = {f.name: (getattr(pub, f.name), getattr(new, f.name))
                 for f in dataclasses.fields(pub)
                 if getattr(pub, f.name) != getattr(new, f.name)}
            if d:
                out[slot] = d
        return out

    # ---- installation ----------------------------------------------------
    def install(self) -> "Model":
        """Patch the vendored package in place. `restore()` undoes it."""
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

        # Slot registry first, module setup second: `postcal.setup` and
        # `postcal._active` both read the live registry.
        for slot in list(H.HEAD_CONFIGS):
            H.HEAD_CONFIGS[slot] = self.head(slot)
        for name, mod in zip(self.module_names, self.modules):
            if hasattr(mod, "setup"):
                mod.setup(self.ctxs[name])

        _STATE["installed"] = self
        return self

    # ---- running ---------------------------------------------------------
    def predict(self, E_full, train_idx, Y_train, slot: str,
                test_idx: Optional[Sequence[int]] = None):
        """Fit on `train_idx` and predict, through the installed stack.

        Args:
          E_full:    (n_perts, 8700) float32 feature matrix, all rows.
          train_idx: indices into `E_full` of the training perturbations.
          Y_train:   (len(train_idx), n_genes) targets, in `train_idx` order.
          slot:      'cellsim' | 'scperturb' | 'perturbhd_reg' | 'systema' |
                     'perturbhd_hit'. Selects the head configuration and, for
                     `postcal`, whether calibration is active.
          test_idx:  rows to predict; `None` means every row of `E_full`.
        """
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
        """Everything a reader needs to check the spec was understood."""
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
    """JSON-safe rendering of a HeadConfig field value."""
    return list(v) if isinstance(v, tuple) else v


def restore() -> None:
    """Undo `Model.install()`; the package returns to its published state."""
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
    """`with installed(spec) as m:` -- install, yield the Model, always restore."""
    m = Model(spec).install()
    try:
        yield m
    finally:
        restore()


def resolved_heads(spec: dict) -> Dict[str, Any]:
    """Resolved `HeadConfig` for all five slots, without installing anything."""
    return Model(spec).heads()


def head_diff(spec: dict) -> Dict[str, Dict[str, Any]]:
    """Per slot, the fields a spec changes relative to the published package."""
    return Model(spec).head_diff()
