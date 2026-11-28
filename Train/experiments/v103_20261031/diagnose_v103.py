"""Diagnose saved ensembles; evaluation labels never become training targets.

No optimization, score edits, fusion weight search, seed selection or retraining.
"""
from pathlib import Path
import itertools, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v103_20261031_comparison/ensemble_diagnosis'
OUT.mkdir(parents=True, exist_ok=False)
METHODS = {'V10.1': 'v101', 'V10.2-LS': 'v102ls', 'V10.3': 'v103'}
N = 3164
SEEDS = list(range(2026, 2031))
IDS = np.arange(N)
K = np.arange(500, 1001)
ranks, raw, aggregate_rank, mapping = {}, {}, {}, None
summary, pair_rows, vote_rows, composition, changes, consistency = [], [], [], [], [], []
reference_results = pd.read_csv(ROOT/'results/v103_20261031_comparison/tail_summary.csv')

for method, prefix in METHODS.items():
    matrices, scores = [], []
    for seed in SEEDS:
        path = ROOT/f'results/{prefix}_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        frame = pd.read_csv(path).sort_values('compact_id').reset_index(drop=True)
        np.testing.assert_array_equal(frame.compact_id, IDS)
        if mapping is None:
            mapping = frame[['compact_id', 'rna_name', 'rna_type', 'known_label_evaluation_only']].copy()
        else:
            np.testing.assert_array_equal(frame.rna_name, mapping.rna_name)
            np.testing.assert_array_equal(frame.known_label_evaluation_only, mapping.known_label_evaluation_only)
        score = frame.ranking_score.to_numpy()
        order = np.lexsort((IDS, -score))
        rank = np.empty(N, dtype=np.int64); rank[order] = np.arange(1, N+1)
        matrices.append(rank); scores.append(score)
    ranks[method], raw[method] = np.stack(matrices), np.stack(scores)

y = mapping.known_label_evaluation_only.to_numpy().astype(bool)
types = mapping.rna_type.to_numpy()
assert y.sum() == 941

for method in METHODS:
    rank, score = ranks[method], raw[method]
    # Mathematically an affine transform of mean ordinal rank. Reproduce the
    # original floating-point percentile implementation as well, because near
    # ties can otherwise swap a pair without changing the mathematical sum.
    mean_rank = rank.mean(0)
    percentiles = np.linspace(1, 0, N)[rank-1]
    order = np.lexsort((IDS, -percentiles.mean(0)))
    final_rank = np.empty(N, dtype=np.int64); final_rank[order] = np.arange(1, N+1)
    aggregate_rank[method] = final_rank
    h = np.cumsum(y[order[:1000]])
    ensemble_tail = float(np.mean(h[499:]/K))
    expected = reference_results[(reference_results.method == method) &
        (reference_results.aggregation == 'rank_percentile_mean')].precision_mean_500_1000.iloc[0]
    np.testing.assert_allclose(ensemble_tail, expected, atol=1e-12)
    single_tail = []
    for r in rank:
        o = np.lexsort((IDS, r)); hits = np.cumsum(y[o[:1000]])
        single_tail.append(float(np.mean(hits[499:]/K)))
    raw_order = np.lexsort((IDS, -score.mean(0)))
    raw_hits = np.cumsum(y[raw_order[:1000]])
    row = {'method': method, 'single_tail_mean': float(np.mean(single_tail)),
           'single_tail_sd': float(np.std(single_tail, ddof=1)),
           'percentile_ensemble_tail': ensemble_tail,
           'ensemble_gain_over_single_mean_pp': 100*(ensemble_tail-np.mean(single_tail)),
           'raw_mean_ensemble_tail': float(np.mean(raw_hits[499:]/K)),
           'mean_per_RNA_rank_sd': float(rank.std(0, ddof=1).mean()),
           'median_per_RNA_rank_sd': float(np.median(rank.std(0, ddof=1))),
           'mean_single_Top1000_hits': float(((rank <= 1000) & y[None]).sum(1).mean()),
           'ensemble_Top1000_hits': int(h[-1])}
    for label_name, mask in [('known_reference', y), ('not_in_reference', ~y)]:
        for typ in ['all', 'lncrna', 'mirna', 'mrna']:
            selected = mask if typ == 'all' else mask & (types == typ)
            consistency.append({'method': method, 'group': label_name, 'rna_type': typ,
                'nodes': int(selected.sum()), 'mean_rank': float(rank[:, selected].mean()),
                'mean_rank_sd_across_models': float(rank[:, selected].std(0, ddof=1).mean()),
                'median_rank_sd_across_models': float(np.median(rank[:, selected].std(0, ddof=1)))})
    for i, j in itertools.combinations(range(5), 2):
        for cutoff in [500, 900, 1000]:
            a, b = rank[i] <= cutoff, rank[j] <= cutoff
            pair_rows.append({'method': method, 'seed_a': SEEDS[i], 'seed_b': SEEDS[j], 'top_k': cutoff,
                'spearman_all_nodes': float(spearmanr(rank[i], rank[j]).statistic),
                'selected_intersection': int((a & b).sum()),
                'known_intersection': int((a & b & y).sum()),
                'not_in_reference_intersection': int((a & b & ~y).sum())})
    for cutoff in [500, 900, 1000]:
        votes = (rank <= cutoff).sum(0)
        final = final_rank <= cutoff
        for vote in range(6):
            for label_name, label in [('known_reference', y), ('not_in_reference', ~y)]:
                mask = (votes == vote) & label
                vote_rows.append({'method': method, 'top_k': cutoff, 'votes': vote,
                    'group': label_name, 'nodes': int(mask.sum()),
                    'ensemble_selected': int((mask & final).sum())})
        for typ in ['lncrna', 'mirna', 'mrna']:
            selected = final & (types == typ)
            composition.append({'method': method, 'top_k': cutoff, 'rna_type': typ,
                'selected': int(selected.sum()), 'known_hits': int((selected & y).sum()),
                'not_in_reference': int((selected & ~y).sum())})
        row[f'known_union_{cutoff}'] = int(((votes > 0) & y).sum())
        row[f'known_at_least_three_{cutoff}'] = int(((votes >= 3) & y).sum())
        row[f'known_all_five_{cutoff}'] = int(((votes == 5) & y).sum())
    summary.append(row)

for cutoff in [500, 900, 1000]:
    before = aggregate_rank['V10.1'] <= cutoff
    after = aggregate_rank['V10.3'] <= cutoff
    for status, mask in [('retained', before & after), ('lost_from_new', before & ~after),
                         ('added_in_new', ~before & after)]:
        for typ in ['all', 'lncrna', 'mirna', 'mrna']:
            nodes = mask if typ == 'all' else mask & (types == typ)
            changes.append({'top_k': cutoff, 'status': status, 'rna_type': typ,
                            'nodes': int(nodes.sum()), 'known_hits': int((nodes & y).sum()),
                            'not_in_reference': int((nodes & ~y).sum())})

node_table = mapping.copy()
for method in METHODS:
    r = ranks[method]
    node_table[method+'_mean_rank'] = r.mean(0)
    node_table[method+'_rank_sd'] = r.std(0, ddof=1)
    node_table[method+'_ensemble_rank'] = aggregate_rank[method]
    for cutoff in [500, 900, 1000]:
        node_table[method+f'_votes_{cutoff}'] = (r <= cutoff).sum(0)
    for i, seed in enumerate(SEEDS):
        node_table[method+f'_rank_{seed}'] = r[i]

frames = {'summary.csv': pd.DataFrame(summary), 'seed_pair_agreement.csv': pd.DataFrame(pair_rows),
          'votes_and_ensemble_selection.csv': pd.DataFrame(vote_rows),
          'ensemble_type_composition.csv': pd.DataFrame(composition),
          'ensemble_membership_changes.csv': pd.DataFrame(changes),
          'rank_consistency_by_group.csv': pd.DataFrame(consistency),
          'RNA_rank_diagnostics.csv': node_table}
for filename, frame in frames.items():
    frame.to_csv(OUT/filename, index=False, encoding='utf-8-sig')
(OUT/'protocol.json').write_text(json.dumps({'mode': 'read-only diagnostic of completed predictions',
    'labels_used_for_descriptive_evaluation_only': True, 'no_training': True,
    'no_fusion_weight_or_cutoff_search': True,
    'not_in_reference_is_not_a_verified_negative': True,
    'old_metrics_reproduced_exactly': True}, indent=2), encoding='utf-8')
print(frames['summary.csv'].to_string(index=False))
print(frames['seed_pair_agreement.csv'].groupby(['method', 'top_k']).mean(numeric_only=True).to_string())
print(frames['ensemble_membership_changes.csv'].query("rna_type == 'all'").to_string(index=False))
print(frames['ensemble_type_composition.csv'].to_string(index=False))
