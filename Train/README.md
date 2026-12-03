# R2Rank training

R2Rank learns to select control nodes in a heterogeneous pancreatic cancer RNA network. A heterogeneous graph transformer (HGT) encodes the current network state. A policy trained with proximal policy optimization (PPO) first selects an RNA type and then a node of that type. Two reference policies provide a prior ranking. Matched zero-forcing simulations estimate the additional coverage attributable to each candidate, and an incremental ranker uses this evidence to refine the prior.

## Reproduce the published ranking

From the repository root, run the following commands with Python 3.11. Replace the archive path with the location of the extracted reproducibility package and choose a new output directory.

```bash
python -m pip install -r requirements.txt
python run.py reproduce --assets "../R2Rank_Repository_Package_20261128" --out outputs/replay_01
```

This command reconstructs the ranking from the saved prior scores and the mean of the five fitted score corrections. It runs on CPU without retraining. The output file `R2Rank_reconstructed_ranking.csv` contains 3,164 RNAs. The first 100, 200 and 500 candidates contain 82, 147 and 239 reference RNAs, respectively.

## Training implementation

| Stage | Source files |
| --- | --- |
| Heterogeneous graph encoding, type-aware policy and PPO | [Graph encoder](src/rna_controlrank/graph_encoder.py), [policy](src/rna_controlrank/policy.py), [PPO](src/rna_controlrank/ppo.py) |
| Shared policy training and reference policies | [Shared policy](src/rna_controlrank/train_shared_base.py), [type warm-up](src/rna_controlrank/train_type_warmup.py), [reference A](src/rna_controlrank/train_reference_a.py), [reference B](src/rna_controlrank/train_reference_b.py) |
| Matched zero-forcing simulations | [Build the simulation evidence](experiments/v20_global_supervision_20261101/build.py) |
| Constrained incremental ranking | [Train the final ranker](experiments/v20_global_supervision_20261101/run_v20.py) |

## Train the incremental ranker

This stage uses a CUDA-enabled PyTorch installation with a GPU available as `cuda:0`. From the repository root, install the model dependencies and prepare a new workspace using the extracted archive:

```bash
python -m pip install -r requirements-model.txt
python Train/prepare_workspace.py --assets "../R2Rank_Repository_Package_20261128" --out "../R2Rank_training_workspace"
cd "../R2Rank_training_workspace"
python experiments/v20_global_supervision_20261101/run_v20.py --mode train
```

The ranker performs 600 optimizer updates for each of five seeds using frozen upstream models and cached simulation evidence. Each seed's final correction is the average of the corrections saved at the ends of the last ten training cycles. 
