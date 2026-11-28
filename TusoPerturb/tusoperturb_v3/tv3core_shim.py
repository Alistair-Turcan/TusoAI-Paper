"""Expose the base prediction head and slot registry to calibration."""

# Populated by `tusoperturb_v3.spec.boot()`. Keys used by `postcal`:
#   "head_predict" -> tusoperturb.predictor.head_predict as shipped
#   "H"            -> the tusoperturb.heads module object
_BASE: dict = {}
