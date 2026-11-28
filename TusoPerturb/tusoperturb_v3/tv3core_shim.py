"""Compatibility shim so the vendored `postcal.py` runs outside the harness.

`postcal.py` in this repository is a byte-for-byte copy of the module that was
executed for every number reported in `ablations_v3/`. Keeping it byte-identical
is the point: a re-implementation would be a different object from the one that
was measured, and no amount of code review would prove the two agree.

The cost of that choice is that `postcal.py` reaches for the run harness by
name. It does exactly two such lookups::

    import tv3core as C
    C._BASE["head_predict"]                 # the published, un-overridden head
    C._BASE["H"].HEAD_CONFIGS               # the live slot -> HeadConfig registry

This module supplies both. `tusoperturb_v3.spec.boot()` fills `_BASE` from the
vendored package and registers this module under the top-level name `tv3core`,
so the `import tv3core` inside `postcal` resolves here instead of failing.

Nothing else from the harness is emulated, and nothing here is used by the
model itself -- only by `postcal`.
"""

# Populated by `tusoperturb_v3.spec.boot()`. Keys used by `postcal`:
#   "head_predict" -> tusoperturb.predictor.head_predict as shipped
#   "H"            -> the tusoperturb.heads module object
_BASE: dict = {}
