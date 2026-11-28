# TusoAI final methods (GPT-5.4 Nano)

The nine final methods produced by TusoAI with the GPT-5.4 Nano backbone, one per
benchmark task. These are the methods behind the main performance figure.

Each linked directory has the method code and a README with usage instructions. The nine packages omit the raw data, trained weights, and benchmark harness.

| # | Repository | Task | Entry point | Accuracy vs best published | Speed |
|---|---|---|---|---|---|
| 01 | [`01-rna-to-protein-prediction`](01-rna-to-protein-prediction/) | RNA→Protein prediction | `method.fit_predict()` | +33.7% vs totalVI (improves) | 42.3x |
| 02 | [`02-spatial-transcript-prediction`](02-spatial-transcript-prediction/) | Spatial transcript prediction | `best_method_pkg.predict_spatial_expression()` | +9.0% vs Tangram (improves) | 26.5x |
| 03 | [`03-spatial-clustering`](03-spatial-clustering/) | Spatial clustering | `method.fit_spatial_clusters()` | +5.8% vs SCAN-IT (improves) | 31.7x |
| 04 | [`04-bulk-rna-deconvolution`](04-bulk-rna-deconvolution/) | Bulk RNA deconvolution | `method.deconvolve()` | +9.8% vs scaden (improves) | 4.9x |
| 05 | [`05-rna-to-atac-prediction`](05-rna-to-atac-prediction/) | RNA→ATAC prediction | `method.predict_atac()` | +4.6% vs LS_Lab (matches) | 0.59x (i.e. 1.7x slower) |
| 06 | [`06-spatially-variable-genes`](06-spatially-variable-genes/) | Spatially variable genes | `method.score_spatial_variability()` | +4.7% vs SPARK-X (improves) | 11.0x |
| 07 | [`07-rna-atac-integration`](07-rna-atac-integration/) | RNA+ATAC integration | `method.integrate()` | +4.5% vs Multigrate (matches) | 7.7x |
| 08 | [`08-rna-protein-integration`](08-rna-protein-integration/) | RNA+Protein integration | `method.embed()` | -0.4% vs Multigrate (matches) | 10.3x |
| 09 | [`09-spatial-deconvolution`](09-spatial-deconvolution/) | Spatial deconvolution | `method.deconvolve_spots()` | -2.8% vs Cell2location (matches) | 59.8x |

Method code is byte-identical to the frozen benchmark archive. Every entry point in
this collection was executed on small synthetic inputs during packaging to confirm it
imports, runs and returns the documented shape.
