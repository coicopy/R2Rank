"""V10.2: reachable coverage-stratified contexts; otherwise unchanged V10.1.

Four independent, seeded all-node random legal paths supply 20/40/60/80%
contexts. No reference labels, old Top500 anchors or metric-driven selection.
"""
from pathlib import Path
import json, sys, copy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/v101_20261031'))
import run_v101 as previous
from run_v101 import harness, np, torch, write_json, sha, TYPES
from rna_controlrank.environment import Simulator
import rna_controlrank.references as references_module

OLD_CONTEXTS = references_module.make_contexts
CONFIG = {**harness.CONFIG,
    'version': 'V10.2 coverage-stratified reachable contexts',
    'coverage_targets': [0., .2, .4, .6, .8],
    'background_paths': 'four independent fixed-seed all-node random legal orders',
    'background_choice': 'nearest distinct nonterminal reachable state at the first target crossing',
    'historical_anchor_used_for_contexts': False,
    'only_change_from_V10_1': 'background construction; unchanged model, candidates, losses and optimizer',
    'new_PPO_updates': 0, 'known_labels_in_training': False,
    'coverage_preflight': 'paired 30-cycle frozen V10.1 vs V10.2 dry runs, five seeds',
    'preflight_acceptance': {
        'maximum_absolute_coverage_error': .03,
        'legal_candidates_each_context': 22,
        'minimum_relative_candidate_coverage_vs_old_dry_run': .8,
        'minimum_mean_common_contexts_positive_pairs': 2.,
        'maximum_initial_only_fraction_positive_pairs': .25,
        'minimum_positive_global_pairs_total_each_seed': 1,
        'pooled_continuation_dependent_fraction_increases': True},
    'implementation_sources': {'v102': sha(__file__), 'v101': sha(previous.__file__),
                               'v10': sha(previous.parent.__file__),
                               'harness': sha(harness.__file__)},
}
harness.CONFIG.clear()
harness.CONFIG.update(CONFIG)


def reachable_context(data, seed, index, target):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 102731, index]))
    order = rng.permutation(data.nodes)
    sim = Simulator(data)
    state = np.zeros(data.nodes, dtype=bool)
    path, calls = [], 0
    best = {'black': state.copy(), 'path': [], 'error': target}
    for node in order:
        if state[node]:
            continue
        state, _, done = sim.transition(state, int(node))
        path.append(int(node)); calls += 1
        error = abs(float(state.mean())-target)
        if not done and error < best['error']:
            best = {'black': state.copy(), 'path': path.copy(), 'error': error}
        if state.mean() >= target or done:
            break
    assert not best['black'].all() and best['black'].any()
    name = f'coverage_{int(target*100)}_random_path{index}'
    return {'name': name, 'black': best['black'], 'path': best['path']}, {
        'name': name, 'requested_coverage': target, 'actual_coverage': float(best['black'].mean()),
        'absolute_error': float(best['error']), 'controlled': int(best['black'].sum()),
        'selected_actions': len(best['path']), 'construction_calls': calls,
        'source_path_index': index, 'source': 'independent all-node random legal path'}


def make_contexts(data, anchor, seed):
    # anchor remains an input of the inherited interface; it does not determine
    # any new path, background or coverage target in this version.
    contexts = [{'name': 'initial', 'black': np.zeros(data.nodes, dtype=bool), 'path': []}]
    reports, calls = [], 0
    for index, target in enumerate(CONFIG['coverage_targets'][1:]):
        context, report = reachable_context(data, seed, index, target)
        contexts.append(context); reports.append(report); calls += report['construction_calls']
    assert len({context['black'].tobytes() for context in contexts}) == 5
    return contexts, {'background_construction_calls': calls, 'all_states_reachable': True,
                      'historical_anchor_used_for_contexts': False,
                      'source_uses_biomarker_labels': False, 'coverage_selection': reports,
                      'contexts': [{'name': context['name'], 'controlled': int(context['black'].sum()),
                                    'path': context['path']} for context in contexts]}


def signal_summary(records):
    roots, changed, immediate_equal, local_pairs, local_ties = 0, 0, 0, 0, 0
    global_pairs, initial_only, shared_support = 0, 0, 0
    for record in records:
        for context in record['contexts']:
            values = []
            for root in context['results']:
                delta = np.array([case['delta'] for case in root['cases']])
                roots += 1
                changed += int(np.ptp(delta) > 0)
                immediate_equal += int(np.all(delta == root['gain1']))
                values.append(delta.mean())
            values = np.asarray(values)
            a, b = np.triu_indices(len(values), k=1)
            local_pairs += len(a)
            local_ties += int((np.abs(values[a]-values[b]) < 1e-8).sum())
        target = record['global_supervision']
        difference = np.asarray(target['difference'])
        support = np.asarray(target['common_contexts'])
        positive = difference > 1e-8
        global_pairs += int(positive.sum())
        initial_only += int((positive & (support == 1)).sum())
        shared_support += int(support[positive].sum())
    return {**previous.coverage_row(records), 'global_positive_pairs': global_pairs,
            'mean_common_contexts_positive_pairs': shared_support/max(global_pairs, 1),
            'initial_only_fraction_positive_pairs': initial_only/max(global_pairs, 1),
            'continuation_dependent_fraction': changed/max(roots, 1),
            'all_plans_equal_immediate_fraction': immediate_equal/max(roots, 1),
            'local_tied_pair_fraction': local_ties/max(local_pairs, 1)}


def build_with_contexts(graph, seed, generator):
    references_module.make_contexts = generator
    try:
        return harness.build(graph, seed)
    finally:
        references_module.make_contexts = make_contexts


def check(graph, out):
    # Run the inherited loss-gradient, reachability and freeze checks first.
    previous.synthetic_refill_checks()
    previous.BASE_CHECK(graph, out)
    rows, context_rows, decisions = [], [], []
    thresholds = CONFIG['preflight_acceptance']
    for seed in range(2026, 2031):
        old = build_with_contexts(graph, seed, OLD_CONTEXTS)
        new = build_with_contexts(graph, seed, make_contexts)
        proposer, net, background, provenance, refs = new
        frozen_refs = [copy.deepcopy(model.state_dict()) for model in refs]
        frozen_net = copy.deepcopy(net.state_dict())
        assert torch.isfinite(net.features).all()
        assert net.features.shape == old[1].features.shape
        # Independent CUDA scatter/reductions can differ by a few float32 ULPs;
        # equality of model weights is checked exactly, scores numerically.
        np.testing.assert_allclose(net.base.cpu(), old[1].base.cpu(), atol=3e-6, rtol=1e-6)
        coverage_ok = True
        for index, context in enumerate(net.contexts):
            state = np.zeros(graph.data.nodes, dtype=bool)
            sim = Simulator(graph.data)
            for node in context['path']:
                assert not state[node]
                state, _, _ = sim.transition(state, int(node))
            np.testing.assert_array_equal(state, context['black'])
            assert not state.all() and int((~state).sum()) >= 22
            expected = CONFIG['coverage_targets'][index]
            actual = float(state.mean())
            error = abs(actual-expected)
            coverage_ok &= error <= thresholds['maximum_absolute_coverage_error']
            for model in refs:
                with torch.no_grad():
                    logits, value = model(state)
                assert torch.isfinite(logits[0, ~torch.as_tensor(state, device=graph.device)]).all()
                assert torch.isfinite(value).all()
            context_rows.append({'seed': seed, 'context': context['name'], 'target': expected,
                                 'actual': actual, 'absolute_error': error,
                                 'legal_candidates': int((~state).sum()), 'replay_exact': True})
        records = {'V10.1_old_backgrounds': [], 'V10.2_coverage_backgrounds': []}
        for cycle in range(1, 31):
            for name, built in [('V10.1_old_backgrounds', old), ('V10.2_coverage_backgrounds', new)]:
                examples, record = previous.matched_search(built[0], built[1], seed, cycle)
                assert len(examples) == 5 and all(len(c['roots']) == 22 for c in record['contexts'])
                assert record['simulation_calls'] <= 800
                records[name].append(record)
        before = signal_summary(records['V10.1_old_backgrounds'])
        after = signal_summary(records['V10.2_coverage_backgrounds'])
        gates = {'coverage_targets_reachable': bool(coverage_ok),
                 'candidate_coverage_preserved': bool(after['unique_candidates_all_cycles'] >=
                     thresholds['minimum_relative_candidate_coverage_vs_old_dry_run']*before['unique_candidates_all_cycles']),
                 'mean_common_support_at_least_two': bool(after['mean_common_contexts_positive_pairs'] >=
                     thresholds['minimum_mean_common_contexts_positive_pairs']),
                 'at_least_75pct_positive_pairs_have_later_support': bool(after['initial_only_fraction_positive_pairs'] <=
                     thresholds['maximum_initial_only_fraction_positive_pairs']),
                 'positive_global_comparisons_exist': bool(after['global_positive_pairs'] >= 1)}
        decisions.append({'seed': seed, 'gates': gates, 'passed': all(gates.values())})
        assert all(all(torch.equal(value, model.state_dict()[name]) for name, value in saved.items())
                   for model, saved in zip(refs, frozen_refs))
        assert all(torch.equal(value, net.state_dict()[name]) for name, value in frozen_net.items())
        for name, values in [('V10.1_old_backgrounds', before), ('V10.2_coverage_backgrounds', after)]:
            rows.append({'seed': seed, 'method': name, 'no_parameter_updates': True, **values})
        write_json(out/f'seed{seed}_backgrounds.json', background)
        harness.emit({'phase': 'background_and_support_check', 'seed': seed,
                      'actual_coverage': [float(c['black'].mean()) for c in net.contexts],
                      'before': before, 'after': after, 'decision': decisions[-1]})
    frame = harness.pd.DataFrame(rows)
    frame.to_csv(out/'frozen_background_comparison.csv', index=False, encoding='utf-8-sig')
    harness.pd.DataFrame(context_rows).to_csv(out/'reachable_contexts.csv', index=False, encoding='utf-8-sig')
    old_information = float(frame[frame.method == 'V10.1_old_backgrounds'].continuation_dependent_fraction.mean())
    new_information = float(frame[frame.method == 'V10.2_coverage_backgrounds'].continuation_dependent_fraction.mean())
    pooled_information_ok = new_information > old_information
    passed = all(d['passed'] for d in decisions) and pooled_information_ok
    report = json.loads((out/'preflight_checks.json').read_text(encoding='utf-8'))
    report.update({'passed': passed, 'background_decisions': decisions,
                   'acceptance_thresholds_fixed_before_run': thresholds,
                   'old_continuation_dependent_fraction': old_information,
                   'new_continuation_dependent_fraction': new_information,
                   'pooled_information_increased': pooled_information_ok,
                   'no_known_labels_loaded': True, 'dry_run_parameter_updates': 0,
                   'coverage_targets': CONFIG['coverage_targets'],
                   'training_allowed': passed})
    write_json(out/'preflight_checks.json', report)
    harness.emit({'phase': 'preflight_complete', 'passed': passed,
                  'training_allowed': passed, 'old_information': old_information,
                  'new_information': new_information})
    if not passed:
        raise RuntimeError('V10.2 preflight evidence insufficient; do not start ranking training. See saved decisions.')


def evaluate(data, scores, out):
    previous.evaluate(data, scores, out)
    for filename in ['metrics_per_seed.csv', 'curves_per_seed.csv', 'metrics_mean_sd.csv',
                     'type_composition.csv', 'comparison_to_paper_estimates.csv',
                     'mean_precision_Top500_1000.csv']:
        path = out/filename
        frame = harness.pd.read_csv(path)
        if 'method' in frame:
            frame['method'] = frame.method.replace({'V10.1': 'V10.2'})
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    path = out/'paired_hit_changes.csv'
    frame = harness.pd.read_csv(path).rename(columns={'V10.1': 'V10.2'})
    frame.to_csv(path, index=False, encoding='utf-8-sig')


references_module.make_contexts = make_contexts
harness.check = check
harness.evaluate_all = evaluate

if __name__ == '__main__':
    if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode')+1] == 'train':
        report = json.loads((ROOT/'results/v102_20261031_preflight_verified/preflight_checks.json').read_text(encoding='utf-8'))
        assert report['passed'] and report['training_allowed'], 'Preflight must pass before training'
    harness.main()
