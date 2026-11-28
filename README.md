# R2Rank: Type-Aware Reinforcement Learning for Zero-Forcing-Guided RNA Prioritization in Pancreatic Cancer

![R2Rank framework](assets/framework.png)

## 1. Overview

R2Rank integrates a heterogeneous graph Transformer, type-aware PPO reinforcement learning, and zero-forcing-guided node selection to prioritize pancreatic cancer RNAs. Shared-continuation comparisons and constrained incremental ranking convert control contributions into a network-wide RNA ranking.

The repository is organized as follows:

- `data/`: access information for the network, trained models and reproducibility materials.
- `Sample/`: verification of the processed network and the fixed 50-node subgraphs.
- `Train/`: HGT, PPO, reference policies, prior ranking, matched-control simulation and incremental-ranking source code.
- `Evaluate/`: frozen-ranking reconstruction, performance evaluation and model inspection.
- `Analysis/`: original external-expression and functional-enrichment analysis scripts.
- `results/`: final RNA ranking and compact summary tables.
- `docs/`: detailed running instructions, data provenance and verification notes.

## 2. Dependencies

For result reproduction: Python 3.11, NumPy 1.26.4, pandas 2.0.3 and SciPy 1.13.1.

```bash
python -m pip install -r requirements.txt
```

Model inspection and training-source execution additionally require PyTorch 2.8.0, PyTorch Geometric 2.6.1, scikit-learn 1.5.2 and OSQP 1.1.3. See `requirements-model.txt` and [running instructions](docs/RUNNING.md).

## 3. Quick Start

1. Download this repository and extract it.
2. Obtain and extract the matching reproducibility archive described in [data/README.md](data/README.md). Model weights and large datasets are stored separately from GitHub.
3. Reproduce the saved manuscript results without training:

```bash
python run.py reproduce --assets "../R2Rank_Repository_Package_20261128" --out outputs/replay_01
```

4. Optionally verify the network and 50-node subgraph construction:

```bash
python run.py network --assets "../R2Rank_Repository_Package_20261128" --out outputs/network_01
```

Use the path to the extracted archive folder, not the ZIP file. Select a new output directory for every run. Successful replay recovers Top-100/200/500 hit counts of 82/147/239 and full zero-forcing coverage after 2,155 active selections. The command does not train or update a model.

For training-source organization and optional historical execution, see [Train/README.md](Train/README.md). Final scores use saved averages across the last ten training-cycle endpoints; a single terminal checkpoint does not replace those averages.

## 4. Data and Models

The matching archive includes the frozen network and benchmark, trained models, simulation evidence, final rankings, external-analysis inputs and supporting tables. Its access record and checksum are provided in `data/materials.json`. The archive DOI and public URL will be added when the archive is published.

Data origins and relevant source publications are described in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md). The processed network and released comparison rankings retain their upstream provenance.

## 5. Contacts

Please use the GitHub Issues page for questions after the repository is published. Author contact details and the manuscript citation will be added before release. Code licensing and third-party attribution are documented in `LICENSE_NOTES.md`.
