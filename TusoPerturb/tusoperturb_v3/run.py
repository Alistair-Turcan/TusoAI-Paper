"""Command-line entry point for TusoPerturb v3.

Three subcommands, all runnable with nothing but this repository:

    python -m tusoperturb_v3.run resolve
    python -m tusoperturb_v3.run features --genes TP53,MYC,EGFR --donor K562 \
                                          --out E.npz
    python -m tusoperturb_v3.run predict  --features E.npz --targets Y.npy \
                                          --train-idx train.npy --slot cellsim \
                                          --out P.npy

`resolve` prints exactly what a spec resolves to -- module stack, how `params`
were nested, and every `HeadConfig` field that differs from the published
package -- and is the fastest way to confirm a hand-written spec means what you
intended.

`features` builds the shared 8700-D matrix for any list of gene symbols from the
reference data included in `tusoperturb/data/embeddings/`. Nothing external is needed. The
`perturb_2026` stage loader that `tusoperturb.feature_builder.build_shared_features`
needs is only required to reproduce the *benchmark* panels and targets, not to
build features for your own perturbation list.

`predict` fits the model on your own targets and writes predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import spec as S

DEFAULT_SPEC = Path(__file__).resolve().parent / "configs" / "final_Y02.json"


# ------------------------------------------------------------------- helpers
def _read_genes(args) -> list:
    if args.genes and args.genes_file:
        raise SystemExit("give --genes or --genes-file, not both")
    if args.genes:
        return [g.strip() for g in args.genes.split(",") if g.strip()]
    if args.genes_file:
        return [ln.strip() for ln in Path(args.genes_file).read_text().splitlines()
                if ln.strip() and not ln.startswith("#")]
    raise SystemExit("need --genes or --genes-file")


def _load_matrix(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=True)
        key = "E" if "E" in z else list(z.keys())[0]
        return np.asarray(z[key], dtype=np.float32)
    return np.asarray(np.load(p), dtype=np.float32)


# ------------------------------------------------------------------ resolve
def cmd_resolve(args) -> int:
    sp = S.load_spec(args.spec)
    m = S.Model(sp)
    out = m.summary()
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    print(f"spec id        : {out['id']}")
    print(f"axis           : {out['axis']}")
    print(f"module stack   : {out['modules'] or '(none: published package as-is)'}")
    print(f"params nesting : {out['params_nesting']}")
    for name, p in out["module_params"].items():
        print(f"  params[{name}] = {json.dumps(p, sort_keys=True)}")
    diff = out["head_diff_vs_published"]
    if not diff:
        print("head overrides : none (published SHARED_HEAD / HIT_HEAD)")
    else:
        print("head overrides vs published:")
        for slot in sorted(diff):
            for field, (was, now) in sorted(diff[slot].items()):
                print(f"  {slot:<14s} {field:<18s} {was!r} -> {now!r}")
    return 0


# ----------------------------------------------------------------- features
def cmd_features(args) -> int:
    from tusoperturb.feature_builder import build_features
    genes = _read_genes(args)
    E, offsets, coverage = build_features(genes, args.donor)
    print(f"built {E.shape[0]} x {E.shape[1]} float32 for donor {args.donor!r}")
    for block, (lo, hi) in offsets.items():
        cov = coverage.get(block, "")
        cov = f"  coverage {cov}" if cov != "" else ""
        print(f"  {block:<10s} cols {lo:>5d}-{hi:<5d} ({hi - lo:>5d}){cov}")
    if args.out:
        np.savez_compressed(args.out, E=E, perts=np.array(genes, dtype=object),
                            blocks=json.dumps({k: list(v) for k, v in offsets.items()}),
                            coverage=json.dumps(dict(coverage)))
        print(f"wrote {args.out}")
    return 0


# ------------------------------------------------------------------ predict
def cmd_predict(args) -> int:
    sp = S.load_spec(args.spec)
    E = _load_matrix(args.features)
    Y = np.asarray(np.load(args.targets), dtype=np.float32)
    tr = (np.asarray(np.load(args.train_idx)).astype(int)
          if args.train_idx else np.arange(E.shape[0]))
    te = np.asarray(np.load(args.test_idx)).astype(int) if args.test_idx else None
    if Y.shape[0] != tr.shape[0]:
        raise SystemExit(f"targets have {Y.shape[0]} rows but train-idx has "
                         f"{tr.shape[0]}; they must match and be in the same order")
    with S.installed(sp) as m:
        P = m.predict(E, tr, Y, slot=args.slot, test_idx=te)
    P = np.asarray(P)
    print(f"{m.id}: slot {args.slot}  predictions {P.shape} {P.dtype}")
    if args.out:
        np.save(args.out, P)
        print(f"wrote {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tusoperturb_v3.run",
                                 description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("resolve", help="show what a spec resolves to")
    r.add_argument("--spec", default=str(DEFAULT_SPEC),
                   help="model JSON; defaults to the bundled final Y02 model")
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_resolve)

    f = sub.add_parser("features", help="build the 8700-D matrix for a gene list")
    f.add_argument("--genes", help="comma-separated gene symbols")
    f.add_argument("--genes-file", help="one gene symbol per line")
    f.add_argument("--donor", default="K562",
                   help="cell line for the 5-column DepMap block "
                        "(K562, RPE1, HepG2, Jurkat; unknown falls back to K562)")
    f.add_argument("--out", help="write an .npz with E, perts, blocks, coverage")
    f.set_defaults(fn=cmd_features)

    p = sub.add_parser("predict", help="fit and predict with a spec")
    p.add_argument("--spec", default=str(DEFAULT_SPEC),
                   help="model JSON; defaults to the bundled final Y02 model")
    p.add_argument("--features", required=True, help=".npy or .npz from `features`")
    p.add_argument("--targets", required=True,
                   help=".npy (n_train, n_genes), rows aligned to --train-idx")
    p.add_argument("--train-idx", help=".npy of row indices; default all rows")
    p.add_argument("--test-idx", help=".npy of row indices; default all rows")
    p.add_argument("--slot", default="cellsim",
                   choices=["cellsim", "scperturb", "perturbhd_reg", "systema",
                            "perturbhd_hit"])
    p.add_argument("--out", help="write predictions to this .npy")
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
