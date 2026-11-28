"""V10.2-LS: explicit legal-sharing repair after failed original preflight.

Retain original V10.2 reachable backgrounds and all V10.1 losses/budgets.
Rotate one later context; shared roots must remain white in that context and
the initial context. This changes sampling eligibility, not metric weights.
"""
from pathlib import Path
import sys, json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v102 as base
from run_v102 import previous, harness, np, torch, write_json, sha, TYPES
from rna_controlrank.candidates import stratified_roots

ORIGINAL_SEARCH = previous.matched_search
ORIGINAL_SHARED = previous.shared_candidates
CURRENT = {'legal_mask': None}
CONFIG = {**harness.CONFIG,
    'version': 'V10.2-LS coverage contexts with rotating legally shared candidates',
    'only_change_from_V10_1': 'coverage-stratified backgrounds AND rotating legal shared sampling; model/loss unchanged',
    'change_from_original_V10_2': 'shared candidate eligibility only; original failed preflight preserved',
    'shared_sampling': 'initial AND rotating later context white nodes; same 12 total',
    'rotation': 'later context 1+(cycle-1)%4, fixed independently of labels and metrics',
    'shared_type_slots': '4/4/4 where available; unavailable type slots balanced over available types',
    'losses_and_final_scores_unchanged': True, 'new_PPO_updates': 0,
    'implementation_sources': {'legal_shared': sha(__file__), 'v102': sha(base.__file__),
                               'v101': sha(previous.__file__), 'harness': sha(harness.__file__)},
}
harness.CONFIG.clear()
harness.CONFIG.update(CONFIG)


def legal_shared_candidates(data, adj, black, order, pool, seed):
    if CURRENT['legal_mask'] is None:
        return ORIGINAL_SHARED(data, adj, black, order, pool, seed)
    legal_pool = np.asarray(pool, dtype=bool) & CURRENT['legal_mask'] & ~black
    assert legal_pool.sum() >= 22
    proposals = stratified_roots(data, adj, black, order, legal_pool, seed)
    grouped = [[node for node in proposals if data.true_types[node] == typ] for typ in range(3)]
    roots = []
    counts = []
    for nodes in grouped:
        take = min(4, len(nodes))
        roots.extend(nodes[:take]); counts.append(take)
    # Mirror the legal-type exhaustion principle already used for local roots.
    # Distribute vacant slots over available types; rotate tie-breaking by seed.
    priority = [(seed+i) % 3 for i in range(3)]
    while len(roots) < 12:
        available = [typ for typ in priority if counts[typ] < len(grouped[typ])]
        assert available
        typ = min(available, key=lambda t: counts[t])
        roots.append(grouped[typ][counts[typ]]); counts[typ] += 1
    assert len(set(roots)) == 12 and legal_pool[roots].all()
    return roots


@torch.no_grad()
def matched_search(proposer, discovery, seed, cycle):
    is_new = discovery.contexts[1]['name'].startswith('coverage_')
    selected = 1+(cycle-1) % (len(discovery.contexts)-1) if is_new else None
    CURRENT['legal_mask'] = ~discovery.contexts[selected]['black'] if selected is not None else None
    try:
        examples, record = ORIGINAL_SEARCH(proposer, discovery, seed, cycle)
    finally:
        CURRENT['legal_mask'] = None
    record['legally_shared_context_index'] = selected
    record['shared_type_counts'] = np.bincount(
        discovery.graph.data.true_types[record['shared_roots']], minlength=3).tolist()
    if selected is not None:
        assert not discovery.contexts[selected]['black'][record['shared_roots']].any()
        support = np.asarray(record['global_supervision']['common_contexts'])
        assert (support >= 2).all()
    return examples, record


def check(graph, out):
    class Data:
        nodes = 120
        true_types = np.repeat(np.arange(3), 40)
    data = Data()
    adj = harness.sp.csr_matrix((120, 120), dtype=np.float32)
    white = np.ones(120, dtype=bool)
    white[40:80] = False
    CURRENT['legal_mask'] = white
    try:
        roots = legal_shared_candidates(data, adj, np.zeros(120, dtype=bool),
                                         np.arange(120), np.ones(120, dtype=bool), 103)
    finally:
        CURRENT['legal_mask'] = None
    assert len(roots) == 12 and white[roots].all()
    np.testing.assert_array_equal(np.bincount(data.true_types[roots], minlength=3), [6, 0, 6])
    base.check(graph, out)
    path = out/'preflight_checks.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    report.update({'legal_sharing_repair': True, 'depleted_shared_type_reallocation_check': True,
                   'all_shared_pairs_have_initial_and_rotating_later_support': True,
                   'original_failed_preflight_retained': True,
                   'model_losses_and_score_rules_unchanged': True})
    write_json(path, report)


def evaluate(data, scores, out):
    base.evaluate(data, scores, out)
    for filename in ['metrics_per_seed.csv', 'curves_per_seed.csv', 'metrics_mean_sd.csv',
                     'type_composition.csv', 'comparison_to_paper_estimates.csv',
                     'mean_precision_Top500_1000.csv']:
        path = out/filename
        frame = harness.pd.read_csv(path)
        if 'method' in frame:
            frame['method'] = frame.method.replace({'V10.2': 'V10.2-LS'})
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    path = out/'paired_hit_changes.csv'
    frame = harness.pd.read_csv(path).rename(columns={'V10.2': 'V10.2-LS'})
    frame.to_csv(path, index=False, encoding='utf-8-sig')


previous.shared_candidates = legal_shared_candidates
previous.matched_search = matched_search
previous.parent.matched_search = matched_search
harness.matched_search = matched_search
harness.check = check
harness.evaluate_all = evaluate

if __name__ == '__main__':
    if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode')+1] == 'train':
        report = json.loads((ROOT/'results/v102ls_20261031_preflight/preflight_checks.json').read_text(encoding='utf-8'))
        assert report['passed'] and report['training_allowed'], 'Legal-sharing preflight must pass'
    harness.main()
