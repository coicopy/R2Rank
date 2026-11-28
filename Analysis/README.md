# Biological analysis source

These are preserved source snapshots for GO/KEGG enrichment, external expression, miRNA identity/literature checks and exploratory miR-1292-5p follow-up. Their corresponding input files, protocols and saved results are in the full archive under matching `biology/` subdirectories.

For portable recalculation of the reported serum and enrichment statistics, use `python run.py reproduce --assets PATH --out NEW_DIRECTORY` from the repository root. The archived full matrices and annotation responses are not committed to GitHub.

Original acquisition/analysis scripts can write beside their inputs or contain historical local paths. To study or rerun those workflows, work in a disposable copy of the archive, review the relevant source paths, and retain the recorded sample definitions and correction families. Acquisition scripts may contact external services. They are not run by the portable replay command.

Use `results/top10_miRNA_literature.csv` for the current manuscript evidence classification. Some original analysis snapshots predate the later literature corrections. Exploratory expression or DEK association does not establish direct functional validation of miR-1292-5p.
