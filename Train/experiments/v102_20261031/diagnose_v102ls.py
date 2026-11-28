"""Post-run coverage diagnostics. No labels, metric fitting or parameter updates."""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/v102ls_20261031_comparison'
rows, correlations = [], []
for name in ['V7', 'V9', 'V10', 'V10.1', 'V10.2-LS']:
    scores = []
    for seed in range(2026, 2031):
        if name == 'V7':
            suffix = 'three_seeds' if seed < 2029 else 'extra_two_seeds'
            folder = ROOT / f'results/v7_20261031_{suffix}/seed{seed}'
        elif name == 'V10.2-LS':
            folder = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}'
        elif name == 'V10.1':
            folder = ROOT / f'results/v101_20261031_five_seeds/seed{seed}'
        else:
            folder = ROOT / f'results/{name.lower()}_20261031_five_seeds/seed{seed}'
        records = [json.loads(line) for line in (folder/'training_log.jsonl').read_text(encoding='utf-8').splitlines()]
        unique, all_draws, skipped = set(), 0, 0
        per_cycle = []
        for record in records:
            this_cycle = set()
            for context in record['contexts']:
                unique.update(context['roots'])
                this_cycle.update(context['roots'])
                all_draws += len(context['roots'])
                skipped += len(context.get('skipped_controlled_roots', []))
            per_cycle.append(len(this_cycle))
        row = {'method': name, 'seed': seed, 'unique_candidates_all_cycles': len(unique),
               'mean_unique_candidates_per_cycle': float(np.mean(per_cycle)),
               'root_context_evaluations': all_draws, 'skipped_controlled_contexts': skipped,
               'simulation_calls': sum(record['simulation_calls'] for record in records)}
        for field in ['hop0_weight', 'hop1_weight', 'hop2_weight', 'structure_weight',
                      'lncrna_structure_weight', 'mirna_structure_weight', 'mrna_structure_weight']:
            row['final_'+field] = records[-1]['update'][field]
        if name in ['V10', 'V10.1', 'V10.2-LS']:
            positive_pairs, one_context_pairs, weighted_support = 0, 0, 0
            for record in records:
                target = record['global_supervision']
                delta = np.asarray(target['difference'])
                support = np.asarray(target['common_contexts'])
                positive = delta > 1e-8
                positive_pairs += int(positive.sum())
                one_context_pairs += int((positive & (support == 1)).sum())
                weighted_support += int(support[positive].sum())
            row['global_positive_pairs'] = positive_pairs
            row['initial_only_pair_fraction'] = one_context_pairs/max(positive_pairs, 1)
            row['mean_common_contexts_per_global_pair'] = weighted_support/max(positive_pairs, 1)
        rows.append(row)
        frame = pd.read_csv(folder/'rna_ranking.csv', usecols=['compact_id', 'ranking_score']).sort_values('compact_id')
        scores.append(frame.ranking_score.to_numpy())
    for i, j in itertools.combinations(range(5), 2):
        top_i = set(np.argsort(-scores[i], kind='stable')[:1000])
        top_j = set(np.argsort(-scores[j], kind='stable')[:1000])
        correlations.append({'method': name, 'seed_a': 2026+i, 'seed_b': 2026+j,
                              'all_node_score_spearman': float(spearmanr(scores[i], scores[j]).statistic),
                              'Top1000_candidate_intersection': len(top_i & top_j),
                              'Top1000_candidate_jaccard': len(top_i & top_j)/len(top_i | top_j)})
frame = pd.DataFrame(rows)
frame.to_csv(OUT/'label_free_search_coverage.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(correlations).to_csv(OUT/'label_free_seed_agreement.csv', index=False, encoding='utf-8-sig')
print(frame.groupby('method').mean(numeric_only=True).to_json(orient='index'))
print(pd.DataFrame(correlations).groupby('method').mean(numeric_only=True).to_json(orient='index'))
