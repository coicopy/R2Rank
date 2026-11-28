"""Frozen 2x2 inference: checkpoint parameters x scoring-background features.

Uses last-cycle checkpoints for both families, NOT original last-ten-score
window exports. Diagnostic only; no loss, gradients, fitting, or weight search.
"""
from pathlib import Path
import sys, json, copy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/v102_20261031'))
import run_v102_legal_shared as experiment
from run_v102_legal_shared import base, harness, np, torch, write_json, sha
from rna_controlrank.data import Data
from rna_controlrank.graph_encoder import FullGraph

OUT = ROOT/'results/v103_20261031_cross_inference'
OUT.mkdir(exist_ok=False)
torch.set_num_threads(4)
data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
graph = FullGraph(data)
seeds = list(range(2026, 2031))
scores = {}
source_hashes = {}
for seed in seeds:
    built = {'old_contexts': base.build_with_contexts(graph, seed, base.OLD_CONTEXTS),
             'new_contexts': base.build_with_contexts(graph, seed, base.make_contexts)}
    checkpoints = {'V10.1_weights': ROOT/f'results/v101_20261031_five_seeds/seed{seed}/checkpoint.pt',
                   'V10.2-LS_weights': ROOT/f'results/v102ls_20261031_five_seeds/seed{seed}/checkpoint.pt'}
    for model_name, path in checkpoints.items():
        saved = torch.load(path, map_location=graph.device, weights_only=True)
        assert saved['seed'] == seed and saved['asset_sha256'] == data.asset_sha256
        source_hashes[str(path)] = sha(path)
        for context_name, bundle in built.items():
            net = bundle[1]
            net.load_state_dict(saved['model'])
            net.eval(); net.requires_grad_(False)
            frozen = {key: value.detach().clone() for key, value in net.state_dict().items()}
            features_before = net.features.clone()
            with torch.no_grad():
                score = net.components()[0].cpu().numpy().copy()
            assert np.isfinite(score).all()
            assert torch.equal(features_before, net.features)
            assert all(torch.equal(value, net.state_dict()[key]) for key, value in frozen.items())
            key = model_name+'__'+context_name
            scores.setdefault(key, []).append(score)
    harness.emit({'phase': 'frozen_cross_inference', 'seed': seed, 'conditions': 4,
                  'parameter_updates': 0, 'evaluation_labels_loaded': False})

np.savez_compressed(OUT/'frozen_predictions.npz', **{key: np.stack(value) for key, value in scores.items()})
assert all(sha(path) == value for path, value in source_hashes.items())

# Evaluation starts only after the full prediction pass finishes.
pd = harness.pd
mapping = pd.read_csv(ROOT/'results/v101_20261031_five_seeds/seed2026/rna_ranking.csv').sort_values('compact_id')
ids = mapping.compact_id.to_numpy(); y = mapping.known_label_evaluation_only.to_numpy().astype(bool)
assert len(ids) == 3164 and y.sum() == 941
K = np.arange(500, 1001)
rows, singles = [], []
for name, values in scores.items():
    percentiles = []
    for seed, score in zip(seeds, values):
        order = np.lexsort((ids, -score))
        ranks = np.empty(len(ids)); ranks[order] = np.linspace(1, 0, len(ids))
        percentiles.append(ranks)
        hits = np.cumsum(y[order[:1000]])
        singles.append({'condition': name, 'seed': seed, 'tail_precision': float(np.mean(hits[499:]/K)),
                        **{f'hits_{k}': int(hits[k-1]) for k in [100, 500, 900, 1000]}})
    final = np.mean(percentiles, axis=0)
    order = np.lexsort((ids, -final))
    hits = np.cumsum(y[order[:1000]])
    rows.append({'condition': name, 'tail_precision': float(np.mean(hits[499:]/K)),
                 **{f'hits_{k}': int(hits[k-1]) for k in [100, 500, 900, 1000]}})
pd.DataFrame(rows).to_csv(OUT/'ensemble_metrics.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(singles).to_csv(OUT/'single_seed_metrics.csv', index=False, encoding='utf-8-sig')
write_json(OUT/'protocol.json', {'checkpoint': 'last cycle 30 in both families',
    'not_the_original_last_ten_cycle_score_average': True, 'new_parameter_updates': 0,
    'A_B_and_R_frozen': True, 'evaluation_after_all_predictions': True,
    'checkpoints_unchanged': True, 'source_sha256': source_hashes,
    'purpose': 'isolate frozen inference response to scoring contexts, not replace primary results'})
print(pd.DataFrame(rows).to_string(index=False))
