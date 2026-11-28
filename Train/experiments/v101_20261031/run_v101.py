"""V10.1: partial shared roots plus context-specific refills, 22 legal roots/state.

Only candidate organization changes from V10. Frozen references, learned model,
losses, reference regularization, optimizer, cycles, and export remain identical.
"""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/v10_20261031'))
import run_v10 as parent
from run_v10 import harness, np, torch, write_json, sha, TYPES
from rna_controlrank.environment import Simulator
from rna_controlrank.candidates import stratified_roots
from rna_controlrank.shared_rollout import apply_sequence, common_continuations

OLD_SEARCH = parent.matched_search
BASE_CHECK = parent.check
CONFIG = {**harness.CONFIG,
    'version': 'V10.1 partial sharing with context-specific 22-root refill',
    'search': {**harness.CONFIG['search'], 'shared_candidates_across_contexts': 'partial',
               'shared_candidates': 12, 'shared_type_quotas': [4, 4, 4],
               'per_context_candidates': 22, 'per_context_type_quotas': [7, 7, 8],
               'refill': 'context-specific model/structure/random proposals, no controlled nodes'},
    'global_supervision_roots': 'the 12 shared candidates only; skip controlled shared nodes',
    'local_supervision_roots': 'all 22 legal candidates in each context',
    'coverage_preflight': 'paired 30-cycle frozen dry runs for all five seeds, no labels or updates',
    'only_change_from_V10': 'candidate organization: partial sharing and legal refills',
    'implementation_sources': {'v101': sha(__file__), 'v10': sha(parent.__file__),
                               'v7': sha(parent.previous.__file__), 'harness': sha(harness.__file__)},
}
harness.CONFIG.clear()
harness.CONFIG.update(CONFIG)


def shared_candidates(data, adj, black, order, pool, seed):
    proposals = stratified_roots(data, adj, black, order, pool, seed)
    roots = []
    for typ in range(3):
        roots.extend([node for node in proposals if data.true_types[node] == typ][:4])
    assert len(roots) == 12 and len(set(roots)) == 12
    np.testing.assert_array_equal(np.bincount(data.true_types[roots], minlength=3), [4, 4, 4])
    return roots


def context_candidates(data, adj, black, order, shared, seed):
    legal_shared = [node for node in shared if not black[node]]
    pool = ~black.copy()
    pool[shared] = False
    proposals = stratified_roots(data, adj, black, order, pool, seed)
    roots = legal_shared.copy()
    counts = np.bincount(data.true_types[roots], minlength=3)
    for typ, quota in enumerate([7, 7, 8]):
        available = [node for node in proposals if data.true_types[node] == typ]
        roots.extend(available[:max(0, quota-int(counts[typ]))])
    # Rare depleted types donate unused slots to the other legal types.
    for node in proposals:
        if len(roots) == 22:
            break
        if node not in roots:
            roots.append(node)
    assert len(roots) == 22 and len(set(roots)) == 22
    assert not black[roots].any()
    assert set(legal_shared).issubset(roots)
    assert all(node in shared or node in proposals for node in roots)
    return roots, legal_shared


@torch.no_grad()
def matched_search(proposer, discovery, seed, cycle):
    data = proposer.graph.data
    adj = harness.sp.csr_matrix(data.adjacency.astype(np.float32))
    sim = Simulator(data)
    discovery.eval()
    raw = discovery.raw()
    final = discovery.components(raw)[0].cpu().numpy()
    order = np.lexsort((np.arange(data.nodes), -final))
    shared = shared_candidates(data, adj, discovery.contexts[0]['black'], order,
                               discovery.valid[0].cpu().numpy(), seed+cycle*1000)
    positions = {node: index for index, node in enumerate(shared)}
    cases = np.full((len(discovery.contexts), len(shared), 3), np.nan)
    valid = np.zeros(cases.shape[:2], dtype=bool)
    examples = parent.SearchExamples()
    records, total_calls = [], 0
    for j, context in enumerate(discovery.contexts):
        black = context['black']
        local_score = discovery.context_scores(j, raw).cpu().numpy()
        local_order = np.lexsort((np.arange(data.nodes), -local_score))
        roots, legal_shared = context_candidates(data, adj, black, local_order, shared,
                                                 seed+cycle*1000+j+90871)
        logits, _ = proposer(black)
        control_order = np.lexsort((np.arange(data.nodes), -logits[0].cpu().numpy()))
        excluded = sorted(set(roots) | set(shared))
        plans = common_continuations(data, adj, black, excluded, control_order,
                                     seed+44000+cycle*10+j)
        assert all(not (set(plan) & set(excluded)) for plan in plans)
        calls, baselines, root_records, delta_values = 0, [], [], []
        for plan in plans:
            after, actual, gains = apply_sequence(sim, black, plan)
            calls += len(actual)
            baselines.append({'planned': plan, 'actual': actual, 'step_gains': gains,
                              'controlled': int(after.sum())})
        for node in roots:
            first, gain, _ = sim.transition(black, int(node))
            calls += 1
            delta, root_cases = [], []
            for plan, baseline in zip(plans, baselines):
                after, actual, gains = apply_sequence(sim, first, plan)
                calls += len(actual)
                value = int(after.sum())-baseline['controlled']
                delta.append(value)
                root_cases.append({'continuation_actual': actual, 'continuation_gains': gains,
                                   'controlled': int(after.sum()), 'delta': value})
            delta_values.append(delta)
            root_records.append({'root': int(node), 'gain1': int(gain), 'cases': root_cases,
                                 'mean_delta': float(np.mean(delta)), 'std_delta': float(np.std(delta)),
                                 'origin': 'shared' if node in positions else 'context_refill'})
            if node in positions:
                cases[j, positions[node]] = delta
                valid[j, positions[node]] = True
        assert calls <= 160
        delta_values = np.asarray(delta_values)
        paired = parent.paired_target(delta_values)
        pair_count = int((paired['difference'] > 1e-8).sum())
        examples.append({'context_index': j, 'roots': roots, 'means': delta_values.mean(1),
                         'stds': delta_values.std(1), 'pair_count': pair_count, 'paired': paired})
        records.append({'context': context['name'], 'context_index': j,
                        'controlled_before': int(black.sum()), 'roots': roots,
                        'legal_shared_roots': legal_shared,
                        'context_refill_roots': [node for node in roots if node not in positions],
                        'skipped_controlled_roots': [node for node in shared if black[node]],
                        'baselines': baselines, 'results': root_records, 'pair_count': pair_count,
                        'simulation_calls': calls,
                        'root_type_counts': dict(zip(TYPES, np.bincount(data.true_types[roots], minlength=3).tolist()))})
        total_calls += calls
    target = parent.global_target(cases, valid)
    examples.global_supervision = {'roots': shared, **target}
    global_record = {key: value.tolist() if isinstance(value, np.ndarray) else value
                     for key, value in examples.global_supervision.items()}
    global_record['positive_pairs'] = int((target['difference'] > 1e-8).sum())
    global_record['all_contexts_pair_fraction'] = float((target['common_contexts'] == len(discovery.contexts)).mean())
    return examples, {'cycle': cycle, 'shared_roots': shared, 'simulation_calls': total_calls,
                      'contexts': records, 'global_supervision': global_record,
                      'pair_count': sum(e['pair_count'] for e in examples)}


def synthetic_refill_checks():
    class Data:
        nodes = 120
        true_types = np.repeat(np.arange(3), 40)
    data = Data()
    adjacency = harness.sp.csr_matrix((120, 120), dtype=np.float32)
    order = np.arange(120)
    shared = [0, 1, 2, 3, 40, 41, 42, 43, 80, 81, 82, 83]
    black = np.zeros(120, dtype=bool)
    black[[0, 40, 41, 82]] = True
    roots, retained = context_candidates(data, adjacency, black, order, shared, 19)
    assert len(retained) == 8 and len(roots) == 22
    np.testing.assert_array_equal(np.bincount(data.true_types[roots], minlength=3), [7, 7, 8])
    black[40:80] = True
    depleted, retained = context_candidates(data, adjacency, black, order, shared, 19)
    assert len(depleted) == 22 and not black[depleted].any()
    return {'controlled_shared_slots_refilled': True, 'unique_legal_22_roots': True,
            'per_type_quotas_when_available': True, 'depleted_type_reallocation': True}


def coverage_row(record_list):
    union, per_cycle, evaluations = set(), [], 0
    for record in record_list:
        current = set()
        for context in record['contexts']:
            current.update(context['roots'])
            union.update(context['roots'])
            evaluations += len(context['roots'])
        per_cycle.append(len(current))
    return {'unique_candidates_all_cycles': len(union),
            'mean_unique_candidates_per_cycle': float(np.mean(per_cycle)),
            'root_context_evaluations': evaluations,
            'simulation_calls': sum(record['simulation_calls'] for record in record_list)}


def check(graph, out):
    synthetic = synthetic_refill_checks()
    BASE_CHECK(graph, out)
    rows = []
    for seed in range(2026, 2031):
        proposer, net, _, _, refs = harness.build(graph, seed)
        frozen = [[(name, p.detach().clone()) for name, p in model.named_parameters()] for model in refs]
        records = {'V10_all_shared': [], 'V10.1_partial_shared': []}
        for cycle in range(1, 31):
            for name, search in [('V10_all_shared', OLD_SEARCH), ('V10.1_partial_shared', matched_search)]:
                examples, record = search(proposer, net, seed, cycle)
                records[name].append(record)
                if name == 'V10.1_partial_shared':
                    assert len(record['shared_roots']) == 12
                    assert len(examples) == len(net.contexts)
                    assert all(len(c['roots']) == 22 for c in record['contexts'])
        before = coverage_row(records['V10_all_shared'])
        after = coverage_row(records['V10.1_partial_shared'])
        assert after['unique_candidates_all_cycles'] > before['unique_candidates_all_cycles']
        assert after['mean_unique_candidates_per_cycle'] > before['mean_unique_candidates_per_cycle']
        assert after['root_context_evaluations'] == 22*30*len(net.contexts)
        assert all(all(torch.equal(value, dict(model.named_parameters())[name]) for name, value in params)
                   for model, params in zip(refs, frozen))
        for name, values in [('V10_all_shared', before), ('V10.1_partial_shared', after)]:
            rows.append({'seed': seed, 'method': name, 'frozen_no_updates': True, **values})
        harness.emit({'phase': 'label_free_coverage_check', 'seed': seed, 'V10': before, 'V10.1': after})
    harness.pd.DataFrame(rows).to_csv(out/'frozen_coverage_check.csv', index=False, encoding='utf-8-sig')
    report = json.loads((out/'preflight_checks.json').read_text())
    report.update({'partial_refill_synthetic_checks': synthetic,
                   'coverage_recovered_for_all_five_seeds': True,
                   'coverage_comparison': 'same initial frozen R in both dry runs; not trained models',
                   'shared_candidates': 12, 'per_context_legal_candidates': 22,
                   'coverage_check_cycles': 30, 'coverage_check_seeds': list(range(2026, 2031)),
                   'coverage_check_known_labels_loaded': False, 'coverage_check_optimizer_updates': 0})
    write_json(out/'preflight_checks.json', report)
    harness.emit({'phase': 'preflight_complete', 'passed': True,
                  'coverage_recovered_for_all_five_seeds': True, 'known_labels_loaded': False})


def evaluate(data, scores, out):
    parent.evaluate(data, scores, out)
    for filename in ['metrics_per_seed.csv', 'curves_per_seed.csv', 'metrics_mean_sd.csv',
                     'type_composition.csv', 'comparison_to_paper_estimates.csv',
                     'mean_precision_Top500_1000.csv']:
        path = out/filename
        frame = harness.pd.read_csv(path)
        if 'method' in frame:
            frame['method'] = frame.method.replace({'V10': 'V10.1'})
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    path = out/'paired_hit_changes.csv'
    frame = harness.pd.read_csv(path).rename(columns={'V10': 'V10.1'})
    frame.to_csv(path, index=False, encoding='utf-8-sig')


# Parent checks resolve search through their module's global binding. All
# optimizer/model behavior remains that of V10; no source files are overwritten.
parent.matched_search = matched_search
harness.matched_search = matched_search
harness.check = check
harness.evaluate_all = evaluate

if __name__ == '__main__':
    harness.main()
