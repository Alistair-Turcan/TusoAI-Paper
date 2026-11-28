# TusoAI Paper Methods

Each method has its own directory and README with installation instructions, input formats, and an example. Use the dependencies listed for the method you plan to run.

| Method | Task | Input and output |
| --- | --- | --- |
| [RNA to protein prediction](01-rna-to-protein-prediction/) | Predict surface protein abundance for cells with RNA measurements. | Learns from paired RNA and antibody-derived tag (ADT) measurements and returns predicted protein abundance per query cell. |
| [Spatial transcript prediction](02-spatial-transcript-prediction/) | Impute genes missing from a spatial assay. | Uses genes shared by the spatial assay and a single-cell RNA-seq reference to predict target gene expression at each spatial location. |
| [Spatial clustering](03-spatial-clustering/) | Identify spatial domains in a tissue section. | Takes expression counts and spatial coordinates and assigns one of the requested number of clusters to each spot or cell. |
| [Bulk RNA deconvolution](04-bulk-rna-deconvolution/) | Estimate the cell-type composition of bulk RNA-seq samples. | Uses bulk counts and an annotated single-cell reference to estimate cell-type fractions for each sample. |
| [RNA to ATAC prediction](05-rna-to-atac-prediction/) | Predict chromatin accessibility from gene expression. | Learns from paired RNA and ATAC measurements and predicts accessibility across reference peaks for RNA-only cells. |
| [Spatially variable gene detection](06-spatially-variable-genes/) | Rank genes by spatial structure in their expression. | Takes expression and spot coordinates and returns a spatial variability score for each gene. |
| [RNA and ATAC integration](07-rna-atac-integration/) | Integrate paired single-cell transcriptomic and chromatin accessibility profiles. | Uses RNA counts, ATAC counts, and batch labels to produce a joint, batch-corrected cell embedding. |
| [RNA and protein integration](08-rna-protein-integration/) | Integrate paired RNA and surface protein profiles. | Uses paired CITE-seq RNA and ADT counts and batch labels to produce a joint, batch-corrected cell embedding. |
| [Spatial deconvolution](09-spatial-deconvolution/) | Estimate cell-type composition at each spatial spot. | Combines spatial counts with cell-type reference expression summaries to estimate spot-level proportions. |
| [TusoSWING](tusoswing/) | Fit supervised binary classifiers on prepared embeddings. | Takes training embeddings, binary labels, and query embeddings and returns calibrated class probabilities or predicted labels. The method README lists hyperparameters for Class I, Class II, Mixed, and Missense settings. |
| [TusoPerturb](TusoPerturb/) | Predict responses to gene perturbations. | Uses gene-symbol features and measured training responses to estimate expression responses or continuous phenotype scores, depending on the selected prediction head. |
| [TusoVEP](tusovep/) | Re-score AlphaGenome variant-effect predictions. | Combines AlphaGenome scores with annotations and pooled genomic features, then fits a benchmark-specific model and scores variants on held-out chromosomes. |
| [TusoMissense](TusoMissense/) | Score missense variants in clinical and deep mutational scanning datasets. | Fuses prepared sequence, structure, conservation, and context features to return one score per variant. |
| [TusoE2G](tusoe2g/) | Predict links between SNPs and target genes. | Scores candidate SNP–gene pairs with an ensemble trained on genomic features using leave-one-chromosome-out evaluation. |

## TusoE2G data

The full TusoE2G feature table uses Git LFS. Install Git LFS before cloning, or run `git lfs pull` from an existing clone to fetch it. TusoE2G also includes a demo feature table for the `--demo` workflow.

## Benchmark documentation

See the [Nano benchmark summary](NANO-BENCHMARKS.md) and the [repository audit](AUDIT.md) for reported results, evidence limits, and implementation caveats.
