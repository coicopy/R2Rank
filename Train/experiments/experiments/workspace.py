"""Locate the model inputs and upstream RNA implementation."""

import os
from pathlib import Path
import sys


def workspace():
    default = Path(__file__).resolve().parent.parent
    root = Path(os.environ.get("R2RANK_WORKSPACE", default)).resolve()
    if not (root / "src/rna_controlrank/data.py").is_file():
        raise FileNotFoundError(
            "Set R2RANK_WORKSPACE to the extracted package's implementation directory."
        )
    sys.path.insert(0, str(root / "src"))
    return root

# Directory names are part of the published asset layout.
PRIOR_MODELS = Path("results/v101_20261031_five_seeds")
PRIOR_ORDER = Path("results/v101_20261031_comparison/V10.1_rank_percentile_mean_ranking.csv")
SHARED_PANELS = Path("results/v104_20261031_preflight_verified/shared_bank/questions.jsonl")
CONSTRAINT_INPUTS = Path("results/v12_20261101_five_seeds")
PAIRED_EVIDENCE = Path("results/v20_global_supervision_20261101_bank")
TRAINING_CHECK = Path("results/v20_20261101_preflight/preflight_checks.json")
