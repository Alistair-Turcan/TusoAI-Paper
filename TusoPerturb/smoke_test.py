"""Installation check using real bundled reference values, not simulated responses.

DepMap own_effect values from the four bundled tables are used as mechanical
test targets. They also enter the reference features, so this test must not be
interpreted as predictive evaluation, a held-out study, or an expression demo.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import tusoperturb
from tusoperturb import build_features, heads
from tusoperturb.systema_adapter import REF_DIR, DEPMAP_DIR
from tusoperturb.coessentiality import COESS_DIR
from tusoperturb_v3 import final_spec, spec


def main():
    tables = {
        line: pd.read_parquet(Path(DEPMAP_DIR) / f"{line}.pq").set_index("gene")
        for line in ["K562", "RPE1", "HepG2", "Jurkat"]
    }
    targets = pd.DataFrame({line: table.own_effect for line, table in tables.items()})
    targets = targets.loc[np.isfinite(targets.to_numpy()).all(axis=1)]
    annot = json.loads((Path(REF_DIR) / "annot_gene_names.json").read_text())
    coess = set(json.loads((Path(COESS_DIR) / "depmap_coess_gene_names.json").read_text()))
    ordered = ["TP53", "MYC", "KRAS", "EGFR", "STAT1", "STAT3", "JAK1", "AKT1",
               "MAPK1", "MTOR", "PIK3CA", "CTNNB1", "BRAF", "RB1", "PTEN", "CDK1"]
    ordered += annot
    genes = list(dict.fromkeys(g for g in ordered if g in targets.index and g in coess))[:64]
    assert len(genes) == 64
    Y = targets.loc[genes].to_numpy(dtype=np.float32)
    E, offsets, coverage = build_features(genes, "K562")
    assert E.shape == (64, 8700) and E.dtype == np.float32
    assert np.isfinite(E).all() and offsets == heads.FEATURE_BLOCKS
    assert all(np.any(E[:, lo:hi]) for lo, hi in offsets.values())
    assert all(offsets[a][1] == offsets[b][0]
               for a, b in zip(list(offsets)[:-1], list(offsets)[1:]))
    dep_lo, dep_hi = offsets["depmap"]
    dep_columns = ["own_effect", "own_abs_effect", "pop_mean", "pop_std", "selectivity"]
    for line, table in tables.items():
        features, _, _ = build_features(genes, line)
        np.testing.assert_array_equal(
            features[:, dep_lo:dep_hi],
            table.loc[genes, dep_columns].to_numpy(dtype=np.float32))
        np.testing.assert_array_equal(features[:, :dep_lo], E[:, :dep_lo])
        np.testing.assert_array_equal(features[:, dep_hi:], E[:, dep_hi:])
    combo_genes = ["TP53", "MYC", "TP53+MYC", "TP53+ctrl", "ctrl",
                   "__TUSOPERTURB_MISSING_GENE__"]
    combo, _, _ = build_features(combo_genes, "K562")
    for block, (lo, hi) in offsets.items():
        expected = combo[0, lo:hi] + combo[1, lo:hi]
        if block not in {"reactome", "go_bp", "hallmark", "collectri"}:
            expected = expected / 2
        np.testing.assert_allclose(combo[2, lo:hi], expected, rtol=0, atol=0)
    np.testing.assert_array_equal(combo[3], combo[0])
    assert not combo[4:].any()
    original_head = tusoperturb.head_predict
    published = spec.published_heads()
    train_idx, test_idx = np.arange(48), np.arange(48, 64)
    result = {}
    with threadpool_limits(limits=1), spec.installed(final_spec()) as model:
        resolved = model.heads()
        assert model.id == "Y02" and model.module_names == ["postcal"]
        assert heads.assert_two_head(resolved) == {}
        assert all((resolved[s].knn_tau, resolved[s].knn_feat_pow, resolved[s].shrink)
                   == (7.0, 4.0, 1.4) for s in heads.SHARED_SLOTS)
        hit = resolved["perturbhd_hit"]
        assert hit.knn_feat_weight == "target_corr" and hit.knn_feat_pow == 2.0
        assert hit.weights == (0.1, 0.55, 0.35)
        for slot in ["cellsim", "perturbhd_hit"]:
            pred = np.asarray(model.predict(E, train_idx, Y[train_idx], slot=slot))
            repeat = np.asarray(model.predict(E, train_idx, Y[train_idx], slot=slot))
            restricted = np.asarray(model.predict(
                E, train_idx, Y[train_idx], slot=slot, test_idx=test_idx))
            assert pred.shape == (64, 4) and restricted.shape == (16, 4)
            assert np.isfinite(pred).all() and np.isfinite(restricted).all()
            np.testing.assert_array_equal(pred, repeat)
            ctx = model.ctxs["postcal"]
            assert "_postcal_cal" in ctx
            raw = original_head(E, train_idx, Y[train_idx], resolved[slot], None)
            assert np.max(np.abs(pred - raw)) > 0, "Calibration did not execute"
            result[slot] = {"all_rows_shape": list(pred.shape),
                            "test_only_shape": list(restricted.shape),
                            "finite": True, "repeat_identical": True,
                            "calibration_executed": True}
    assert tusoperturb.head_predict is original_head
    assert heads.HEAD_CONFIGS == published
    print(json.dumps({
        "status": "passed",
        "feature_shape": list(E.shape),
        "feature_blocks": len(offsets),
        "reference_files": len(list((Path(tusoperturb.__file__).parent / "data").rglob("*.*"))),
        "all_four_donor_tables_checked": True,
        "combination_control_and_missing_gene_checks": True,
        "heads": result,
        "package_defaults_restored": True,
        "target_source": "Real bundled DepMap own_effect columns; installation check only.",
        "coverage": coverage,
    }, indent=2))


if __name__ == "__main__":
    main()
