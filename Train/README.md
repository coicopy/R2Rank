# Model implementation

`src/rna_controlrank/` contains the original HGT encoder, type-decomposed policies, PPO updates, zero-forcing environment, candidates and shared continuations. `experiments/` contains the original prior/incremental-ranking implementation and its imported modules.

The final incremental ranker is `experiments/v20_global_supervision_20261101/run_v20.py`. The import chain is V20 → V12 → V108 → V103 → V102 → V101 → V10 → V7 → V5. These version names record source inheritance; they are not multiple proposed final models. The final simulation-bank implementation is `experiments/v20_global_supervision_20261101/build.py`.

## Prepare an isolated historical workspace

```bash
python Train/prepare_workspace.py --assets "../R2Rank_Repository_Package_20261128" --out "../R2Rank_training_workspace"
```

This copies the archived implementation and its data/model dependencies to a new directory, overlays the source code in this repository, and verifies the copies. It refuses an existing destination. Preparation does not train or execute the scientific scripts.

The archived environment used a CUDA-enabled PyTorch build; several historical training paths assume `cuda:0`. Install `requirements-model.txt` with a suitable PyTorch build before optional training. From the prepared workspace, the original D-stage command is:

```bash
python experiments/v20_global_supervision_20261101/run_v20.py --mode train
```

This performs 600 updates per incremental-ranking seed using frozen upstream assets and cached evidence. It creates a new result directory and refuses an existing output. The `--mode check` option also performs optimizer updates; it is not a read-only verification command.

Upstream policy-stage source files are `train_shared_base.py`, `train_type_warmup.py`, `train_reference_a.py` and `train_reference_b.py`. Their original CLI is in `src/rna_controlrank/cli.py`. Full end-to-end training has not been rerun as part of repository preparation. Use the tested `run.py reproduce` entry point to reconstruct the frozen manuscript results exactly.
