"""Diagnose V10.1's saved search signals; no model updates or label loading."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v102_20261031_diagnosis'
OUT.mkdir(exist_ok=True)
rows, background_rows = [], []
for seed in range(2026, 2031):
    folder = ROOT/f'results/v101_20261031_five_seeds/seed{seed}'
    background = json.loads((folder/'background_contexts.json').read_text(encoding='utf-8'))
    for context in background['contexts']:
        background_rows.append({'seed': seed, 'context': context['name'],
                                'controlled': context['controlled'],
                                'controlled_fraction': context['controlled']/3164})
    records = [json.loads(line) for line in (folder/'training_log.jsonl').read_text(encoding='utf-8').splitlines()]
    by_context = {}
    for record in records:
        for context in record['contexts']:
            row = by_context.setdefault(context['context'], {'root_evaluations': 0,
                'instant_gain_one': 0, 'all_plans_equal_instant': 0,
                'plans_disagree': 0, 'local_pairs': 0, 'local_tied_pairs': 0,
                'delta_total': 0., 'gain_total': 0.})
            means = []
            for root in context['results']:
                delta = np.array([case['delta'] for case in root['cases']])
                means.append(delta.mean())
                row['root_evaluations'] += 1
                row['instant_gain_one'] += int(root['gain1'] == 1)
                row['all_plans_equal_instant'] += int(np.all(delta == root['gain1']))
                row['plans_disagree'] += int(np.ptp(delta) > 0)
                row['delta_total'] += float(delta.mean())
                row['gain_total'] += root['gain1']
            left, right = np.triu_indices(len(means), k=1)
            means = np.asarray(means)
            row['local_pairs'] += len(left)
            row['local_tied_pairs'] += int((np.abs(means[left]-means[right]) < 1e-8).sum())
    for name, row in by_context.items():
        n = row['root_evaluations']
        rows.append({'seed': seed, 'context': name, 'root_evaluations': n,
                     'instant_gain_one_fraction': row['instant_gain_one']/n,
                     'all_plans_equal_instant_fraction': row['all_plans_equal_instant']/n,
                     'continuation_dependent_fraction': row['plans_disagree']/n,
                     'local_tied_pair_fraction': row['local_tied_pairs']/row['local_pairs'],
                     'mean_instant_gain': row['gain_total']/n,
                     'mean_paired_marginal_gain': row['delta_total']/n})
frame = pd.DataFrame(rows)
backgrounds = pd.DataFrame(background_rows)
frame.to_csv(OUT/'supervision_by_context.csv', index=False, encoding='utf-8-sig')
backgrounds.to_csv(OUT/'background_coverage.csv', index=False, encoding='utf-8-sig')
summary = pd.DataFrame([{'seed': seed, **{
    column: float(np.average(g[column], weights=g.root_evaluations))
    for column in ['instant_gain_one_fraction', 'all_plans_equal_instant_fraction',
                   'continuation_dependent_fraction', 'local_tied_pair_fraction',
                   'mean_instant_gain', 'mean_paired_marginal_gain']}}
    for seed, g in frame.groupby('seed')]).set_index('seed')
summary.to_csv(OUT/'supervision_by_seed.csv', encoding='utf-8-sig')
print(summary.to_string())
print(frame.groupby('context').mean(numeric_only=True).to_string())
print(backgrounds.groupby('seed').controlled_fraction.agg(['min', 'max']).to_string())
(OUT/'protocol.json').write_text(json.dumps({'source': 'completed V10.1 logs only',
    'no_model_updates': True, 'no_known_labels_loaded': True,
    'no_training_or_metric_reweighting': True}, indent=2), encoding='utf-8')
