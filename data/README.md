# Data and trained models

This repository contains code and compact results. Download the matching full reproducibility archive separately and extract it next to the repository:

```text
workspace/
  R2Rank/                         # this GitHub repository
  R2Rank_Repository_Package_20261128/
    MANIFEST.json
    final_model/
    implementation/
    biology/
    results/
    ...
```

The public Zenodo DOI and download URL are pending. The archive is currently available locally as `R2Rank_Repository_Package_20261128.zip` (approximately 181 MB). Its SHA-256 is recorded in `materials.json`. The initial local extraction may retain the date in the directory name; pass that actual folder to `--assets`.

Do not move individual weight or data files into the GitHub source directories. The portable entry points read them from `--assets`, validate the archive manifest, and write new results only to `--out`.

The archive provides the processed network actually used by R2Rank, not raw TCGA counts or a newly run differential-expression pipeline. Public sources and redistribution notes are described in `../docs/DATA_SOURCES.md` and `../LICENSE_NOTES.md`.
