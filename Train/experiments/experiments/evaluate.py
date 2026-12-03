"""Evaluate the five saved score corrections and their ensemble."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from workspace import workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    workspace()
    from rna_controlrank.data import Data
    from rna_controlrank.evaluation import load_labels

    data = Data("cpu")
    labels = load_labels(data)
    ids = data.mapping.compact_id.to_numpy()
    np.testing.assert_array_equal(ids, np.arange(len(labels)))
    base = None
    scores = {}
    corrections = []
    for seed in range(2026, 2031):
        with np.load(args.models / f"seed{seed}/final_components.npz") as saved:
            if base is None:
                base = saved["base"].copy()
            np.testing.assert_array_equal(base, saved["base"])
            correction = saved["correction"]
            score = base + correction
            np.testing.assert_array_equal(score, saved["score"])
            assert score.shape == labels.shape and np.isfinite(score).all()
            scores[str(seed)] = score
            corrections.append(correction)

    scores["ensemble"] = base + np.mean(corrections, axis=0)
    from build_evidence import GlobalClosure
    from rna_controlrank.environment import Simulator

    local = Simulator(data)
    global_closure = GlobalClosure(data.adjacency)
    controls = []
    rows = []
    for name, score in scores.items():
        order = np.lexsort((ids, -score))
        for scope in ("local", "global"):
            black = np.zeros(len(order), dtype=bool)
            count = 0
            for node in order:
                if black[node]:
                    continue
                if scope == "global":
                    black = global_closure.select(black, int(node))
                else:
                    black, _, _ = local.transition(black, int(node))
                count += 1
                if black.all():
                    break
            assert black.all()
            controls.append((name, scope, count))
        hits = np.cumsum(labels[order])
        for k in range(1, min(1000, len(order)) + 1):
            n = int(hits[k - 1])
            rows.append(
                (name, k, n, n / k, n / labels.sum(), 2 * n / (k + labels.sum()))
            )
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        controls, columns=["replicate", "propagation_scope", "actions_to_full_coverage"]
    ).to_csv(args.out / "control.csv", index=False)
    order = np.lexsort((ids, -scores["ensemble"]))
    ranking = data.mapping.iloc[order].copy()
    ranking["rank"] = np.arange(1, len(order) + 1)
    ranking["ranking_score"] = scores["ensemble"][order]
    ranking.to_csv(args.out / "R2Rank_full_ranking.csv", index=False)
    pd.DataFrame(
        rows, columns=["replicate", "top_k", "known_hits", "precision", "recall", "f1"]
    ).to_csv(args.out / "retrieval.csv", index=False)


if __name__ == "__main__":
    main()
