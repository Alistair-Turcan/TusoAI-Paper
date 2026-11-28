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

These are **sparse**: individual multiome columns are 0.4–33 % complete (e.g.
`signac_score_B_pbmc` is 84.4 % NaN, `scent_beta_B_pbmc` 93.8 % NaN). A link is only observed in a
context where both the peak and the gene were assayed.

---

## Block B — the 23 engineered features

Produced by TusoAI, an LLM-guided code-optimisation loop run over the pgBoost training script plus
an auxiliary epigenomic corpus. They are shipped here as **memoised values**; the generating code
was never delivered, so source attributions below are by name and by the loader inventory, while
the completeness figures are measured directly from `features.parquet`.

| # | feature | meaning | category | source data | % non-null | % zero |
|---|---|---|---|---|---|---|
| 1 | `gencode_promoter_envelope_contains` | In promoter envelope | Distance & TSS proximity | GENCODE v49 GTF | 100 | 99.93 |
| 2 | `is_intronic` | Upstream-TSS tier (see defect 2) | Distance & TSS proximity | GENCODE v49 GTF | 100 | 99.10 |
| 3 | `gencode_landmark_support` | Gene landmark support | Distance & TSS proximity | GENCODE v49 GTF | 100 | 5.50 |
| 4 | `min_transcript_tss_dist` | Min transcript TSS distance | Distance & TSS proximity | GENCODE v49 GTF | 94.38 | 0.00 |
| 5 | `re2g_epimap_tss_proximity` | EpiMap TSS proximity | Distance & TSS proximity | `epimap_score_GM12878.gz` | 100 | 3.39 |
| 6 | `re2g_epimap_tss_signed_proximity` | EpiMap TSS proximity, signed | Distance & TSS proximity | `epimap_score_GM12878.gz` | 100 | 3.39 |
| 7 | `re2g_epimap_score_k562_tss_proximity` | Row-TSS proximity | Distance & TSS proximity | `epimap_score_k562.gz` | 94.48 | 0.00 |
| 8 | `chip_snp_rpm` | Duplicate of #7 (see defect 1) | Distance & TSS proximity | nominally ChIP BAM/bigWig | 94.48 | 0.00 |
| 9 | `re2g_5000_blocks_30_hic_enrichment` | Hi-C block enrichment | 3D contact & ABC | `5000_blocks_30_hic.gz` | 100 | 30.59 |
| 10 | `snp_gene_hic_competition_gap` | Hi-C gene competition gap | 3D contact & ABC | Hi-C block / loop calls | 100 | 97.94 |
| 11 | `hic_gene_support_score` | Hi-C / ABC gene support | 3D contact & ABC | Hi-C + ABC predictions | 100 | 0.00 |
| 12 | `re2g_hic_k562_abc_score_snp_overlap_max` | Max ABC score, K562 | 3D contact & ABC | `dnase-h3k27ac-...hic_K562.gz` | 99.89 | 82.49 |
| 13 | `abc_corrWeighted_x_log1p_ncelltypes` | ABC correlation × cell-type breadth | 3D contact & ABC | `per_gene_weighted_correlation_ABC_...txt` | 96.36 | 0.00 |
| 14 | `graphreglr_max_score` | GraphReg-LR max score | Enhancer activity models | `GraphRegLR_Predictions.gz` | 100 | 83.03 |
| 15 | `re2g_graphreglr_boundary_weighted_score` | GraphReg-LR boundary-weighted | Enhancer activity models | `GraphRegLR_Features_Predictions_Thresholded.gz` | 100 | 98.99 |
| 16 | `re2g_distal_dnase_dnase_eg_softmass_pos_agree_classmax` | Distal DNase evidence mass | Enhancer activity models | `distal_regulation_dnase_..._predictions.gz` | 100 | 70.95 |
| 17 | `re2g_p2_promoter_rank_prox` | P2 promoter signed rank | Promoter class & gene priors | `P2_promoter_class.txt` | 100 | 0.00 |
| 18 | `p2_promoter_positive_proximity_score` | P2 promoter rank, positive part | Promoter class & gene priors | `P2_promoter_class.txt` | 100 | 63.76 |
| 19 | `ubiq_promoter_window_prox_score` | Ubiquitous-expression promoter window | Promoter class & gene priors | `Ubiquitous_expression.txt` | 100 | 0.00 |
| 20 | `snp_gc_content_500bp` | GC content, 500 bp window | Sequence & conservation | GRCh38 primary assembly FASTA | 100 | 0.00 |
| 21 | `re2g_phylop_k562_abc_windows_concordant_score` | phyloP concordant | Sequence & conservation | `phyloP_K562_ABC_windows.txt` | 100 | 0.00 |
| 22 | `re2g_phylop_k562_abc_windows_spike_score` | phyloP spike | Sequence & conservation | `phyloP_K562_ABC_windows.txt` | 100 | 0.00 |
| 23 | `re2g_phylop_k562_abc_windows_mean_regional_conservation` | phyloP regional mean | Sequence & conservation | `phyloP_K562_ABC_windows.txt` | 100 | 0.00 |

Category counts: **Distance & TSS proximity 8, 3D contact & ABC 5, Enhancer activity models 3,
Promoter class & gene priors 3, Sequence & conservation 4**.

Note the contrast with Block A: the engineered features are 94–100 % complete whereas the multiome
features are 0.4–33 % complete. The engineered block gives the model a dense backbone that the
sparse multiome evidence modulates.

---

## Known defects in Block B

Three findings that any reuse, ablation or feature-importance narrative must account for.

**1. `chip_snp_rpm` is an exact duplicate.** It is bit-identical to
`re2g_epimap_score_k562_tss_proximity` across all 6,891,137 rows (Spearman ρ = 1.000000, and
element-wise equality holds). Despite its name it carries no ChIP signal. The model therefore has
**54 distinct columns, not 55**.

**2. `is_intronic` does not encode intron membership.** It is a 4-level ordinal (0/1/2/3). Of the
62,322 links with a non-zero value, exactly 3 fall inside the gene body, while 346,157 links that
*are* inside the gene body score 0. It behaves as a TSS-overlap tier: median |SNP − TSS| offset
falls 3,520 → 2,087 → 592 → 10 bp across levels 0→3, and the training positive rate climbs
monotonically 18.6 % → 48.1 % → 53.4 % → 63.1 %. It is one of the strongest single features in the
block, just not for the reason its name implies.

**3. Heavy collinearity.** Several pairs are near-redundant: `min_transcript_tss_dist` vs
`hic_gene_support_score` (ρ = −0.990), the three phyloP columns with one another (ρ = 0.96–0.99),
and `snp_gene_distance` vs `re2g_epimap_score_k562_tss_proximity` (ρ = −0.984). Tree-split gain
will be diluted arbitrarily across each redundant group.

**A further annotation inconsistency:** the `tss` / `tes` / `snp_position` coordinate columns in
the feature table use a different TSS definition from the published `snp_gene_distance`. For the
2,323 links at `is_intronic == 3`, the median signed (`snp_position` − `tss`) is −10 bp while the
median `snp_gene_distance` is 15,736 bp. Use `snp_gene_distance` for distance-stratified analyses,
not the coordinate columns.

---

## How the model uses the columns

Two of the 55 are given special roles by the estimator's column-role inference, resolved from the
data rather than hardcoded. On this dataset they resolve stably across folds to:

- **grouping column: `closest_tss`** — binary, so the leave-one-stratum-out Platt calibration is a
  two-stratum calibration, not a per-chromosome one
- **distance column: `re2g_epimap_tss_proximity`**

No membership-indicator columns are selected, so the estimator's optional interaction block never
fires and the design matrix stays at 55 columns. Both role columns are excluded from the logistic
arm's candidate pool, leaving 53 candidates there.
