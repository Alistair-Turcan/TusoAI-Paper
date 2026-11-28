# Features

TusoE2G consumes **55 predictors**, in the order given by `data/predictors_55.txt`:
32 published pgBoost predictors (Block A) followed by 23 engineered features (Block B).
`data/predictors_32.txt` is Block A alone — the published pgBoost baseline.

Missing values are **NaN** in `features.parquet`; the model maps non-finite values to 0 before
fitting. There is no `-1` missing sentinel in the feature table (the `-1` convention appears only
in downstream score tables, where it marks links a method did not score).

---

## Block A — the 32 published pgBoost predictors

30 single-cell multiome link scores plus two distance terms.

| # | features |
|---|---|
| 1–30 | `{signac_score, scent_beta, cicero_coaccess}` × `{B, T, mono}_pbmc`, `LCL_shareseq`, `{B, T, mono, eryth, DC}_neurips`, `K562_Xu` |
| 31 | `snp_gene_distance` — SNP-to-TSS distance in bp |
| 32 | `closest_tss` — binary: is this the gene with the TSS closest to the SNP |

Three score types across ten cell-type/dataset contexts:

- **`signac_score`** — Signac peak-to-gene correlation
- **`scent_beta`** — SCENT single-cell regression coefficient
- **`cicero_coaccess`** — Cicero co-accessibility

Contexts: PBMC multiome (B, T, monocyte), SHARE-seq LCL, NeurIPS multiome (B, T, monocyte,
erythroid, dendritic), and Xu et al. K562.


---

## Block B — the 23 engineered features

The engineered feature columns are supplied in the feature table.

| # | feature | meaning | category | source data |
|---|---|---|---|---|
| 1 | `gencode_promoter_envelope_contains` | In promoter envelope | Distance & TSS proximity | GENCODE v49 GTF |
| 2 | `is_intronic` | Upstream-TSS tier | Distance & TSS proximity | GENCODE v49 GTF |
| 3 | `gencode_landmark_support` | Gene landmark support | Distance & TSS proximity | GENCODE v49 GTF |
| 4 | `min_transcript_tss_dist` | Min transcript TSS distance | Distance & TSS proximity | GENCODE v49 GTF |
| 5 | `re2g_epimap_tss_proximity` | EpiMap TSS proximity | Distance & TSS proximity | `epimap_score_GM12878.gz` |
| 6 | `re2g_epimap_tss_signed_proximity` | EpiMap TSS proximity, signed | Distance & TSS proximity | `epimap_score_GM12878.gz` |
| 7 | `re2g_epimap_score_k562_tss_proximity` | Row-TSS proximity | Distance & TSS proximity | `epimap_score_k562.gz` |
| 8 | `chip_snp_rpm` | EpiMap TSS proximity | Distance & TSS proximity | `epimap_score_k562.gz` |
| 9 | `re2g_5000_blocks_30_hic_enrichment` | Hi-C block enrichment | 3D contact & ABC | `5000_blocks_30_hic.gz` |
| 10 | `snp_gene_hic_competition_gap` | Hi-C gene competition gap | 3D contact & ABC | Hi-C block / loop calls |
| 11 | `hic_gene_support_score` | Hi-C / ABC gene support | 3D contact & ABC | Hi-C + ABC predictions |
| 12 | `re2g_hic_k562_abc_score_snp_overlap_max` | Max ABC score, K562 | 3D contact & ABC | `dnase-h3k27ac-...hic_K562.gz` |
| 13 | `abc_corrWeighted_x_log1p_ncelltypes` | ABC correlation × cell-type breadth | 3D contact & ABC | `per_gene_weighted_correlation_ABC_...txt` |
| 14 | `graphreglr_max_score` | GraphReg-LR max score | Enhancer activity models | `GraphRegLR_Predictions.gz` |
| 15 | `re2g_graphreglr_boundary_weighted_score` | GraphReg-LR boundary-weighted | Enhancer activity models | `GraphRegLR_Features_Predictions_Thresholded.gz` |
| 16 | `re2g_distal_dnase_dnase_eg_softmass_pos_agree_classmax` | Distal DNase evidence mass | Enhancer activity models | `distal_regulation_dnase_..._predictions.gz` |
| 17 | `re2g_p2_promoter_rank_prox` | P2 promoter signed rank | Promoter classes | `P2_promoter_class.txt` |
| 18 | `p2_promoter_positive_proximity_score` | P2 promoter rank, positive part | Promoter classes | `P2_promoter_class.txt` |
| 19 | `ubiq_promoter_window_prox_score` | Ubiquitous-expression promoter window | Promoter classes | `Ubiquitous_expression.txt` |
| 20 | `snp_gc_content_500bp` | GC content, 500 bp window | Sequence & conservation | GRCh38 primary assembly FASTA |
| 21 | `re2g_phylop_k562_abc_windows_concordant_score` | phyloP concordant | Sequence & conservation | `phyloP_K562_ABC_windows.txt` |
| 22 | `re2g_phylop_k562_abc_windows_spike_score` | phyloP spike | Sequence & conservation | `phyloP_K562_ABC_windows.txt` |
| 23 | `re2g_phylop_k562_abc_windows_mean_regional_conservation` | phyloP regional mean | Sequence & conservation | `phyloP_K562_ABC_windows.txt` |
