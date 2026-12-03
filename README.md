# R2Rank: Type-Aware Reinforcement Learning for Zero-Forcing-Guided RNA Prioritization in Pancreatic Cancer

<img width="2342" height="2214" alt="fig1（jcim_字号优化版）" src="https://github.com/user-attachments/assets/7e08312a-a5cd-4897-9670-22beb74f7da1" />



## 1. Overview

R2Rank integrates a heterogeneous graph Transformer, type-aware PPO reinforcement learning, and zero-forcing-guided node selection to prioritize pancreatic cancer RNAs. Shared-continuation comparisons and constrained incremental ranking convert control contributions into a network-wide RNA ranking.

The repository is organized as follows:

- `data/`: access information for the network, trained models and reproducibility materials.
- `Sample/`: verification of the processed network and the fixed 50-node subgraphs.
- `Train/`: HGT, PPO, reference policies, prior ranking, matched-control simulation and incremental-ranking source code.
- `Evaluate/`: frozen-ranking reconstruction, performance evaluation and model inspection.
- `results/`: final RNA ranking and compact summary tables.

## 2. Dependencies

For result reproduction: Python 3.11, NumPy 1.26.4, pandas 2.0.3 and SciPy 1.13.1.

```bash
python -m pip install -r requirements.txt
```

Model inspection and training-source execution additionally require PyTorch 2.8.0, PyTorch Geometric 2.6.1, scikit-learn 1.5.2 and OSQP 1.1.3. See `requirements-model.txt` and [running instructions](docs/RUNNING.md).



## 3. Contacts

Please use the GitHub Issues page for questions after the repository is published. Author contact details and the manuscript citation will be added before release. Code licensing and third-party attribution are documented in `LICENSE_NOTES.md`.
