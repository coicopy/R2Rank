All data paths below are relative to the external reproducibility package.

# Sources of included data

## Network, memberships and benchmark rankings

The actual source of the frozen local graph is recorded in `final_model/data/provenance.json` and the network audit in `provenance/network_audit/`. Six upstream relation tables and the historical 50-node sampling script are preserved in `data/upstream_network/`; the fixed compact graph and exact training memberships are in `final_model/data/network.npz`.

The underlying study identifies TCGA-PAAD expression and prior RNA interaction resources as upstream inputs. This package supplies the processed network actually used by R2Rank. It does not contain raw TCGA expression counts or an independently rerun edgeR pipeline. The publication and repository provenance of the reused processed inputs must remain visible when the package is published.

Source publication: HATZFS, https://doi.org/10.1016/j.eswa.2024.125435. The fixed reference list and author-released comparative rankings are retained under `final_model/data/evaluation/`; the original ranking-use note is in `provenance/published_rankings_source_original.md`.

## External expression and identity analyses

The archive includes processed matrices/annotations used by the saved analyses. Public accession pages:

- GSE59856: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE59856
- GSE85589: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85589
- GSE62452: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62452
- GSE60978: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60978
- GSE60979: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60979
- GSE41372: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41372

Not all exploratory datasets are shown in the main figures. Their inclusion preserves the full follow-up record rather than implying all analyses were confirmatory or positive. Exact sample definitions, annotation mappings, correction families and original download records are stored alongside the corresponding analyses.

## Functional annotations

GO/KEGG enrichment uses the stored gene mappings, g:Profiler response snapshots and service version metadata in `biology/03_GO_KEGG_20261103/`. The analysis uses a mapped network-mRNA background and source-specific annotated universes. Reusing the snapshots reproduces the historical annotation state; making a fresh service request may change results.

Literature identifiers and URLs are retained in the current Table 3 CSV, the original evidence records and the dated identity/literature audits. The package contains no full-text publisher article collection.
