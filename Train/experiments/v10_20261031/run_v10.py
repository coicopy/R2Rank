"""V10: shared candidates, paired multi-context targets, final-score supervision.

Read-only inputs are the existing graph and frozen A/B. No evaluation labels
are imported by search, target construction, preflight, or training.
"""
from pathlib import Path
import copy, json, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/v7_20261031'))
import run_v7 as previous
from run_v7 import harness, np, torch, F, write_json, sha, TYPES
from rna_controlrank.environment import Simulator
from rna_controlrank.candidates import stratified_roots
from rna_controlrank.shared_rollout import apply_sequence, common_continuations

CONFIG = {**harness.CONFIG,
    'version': 'V10 paired multi-context consensus ranking',
    'search': {'candidates': 22, 'contexts': 'same five inherited reachable contexts',
               'plans': 3, 'continuation_steps': 2, 'continuation_provider': 'A',
               'shared_candidates_across_contexts': True},
    'local_search_weight': .5, 'global_search_weight': .5,
    'consensus': 'half initial + half mean of pair-common legal later contexts; initial-only fallback',
    'reliability': 'abs(weighted paired mean)/(weighted mean absolute paired difference + 1e-6)',
    'global_support_weight': 'fraction of contexts where both candidates remain legal',
    'missing_candidate': 'skip if already controlled, never treat missing as zero gain',
    'global_loss_target': 'exact components()[0] used for exported global scores',
    'local_loss_target': 'context_scores(j)',
    'global_pair_weight': .5, 'within_pair_weight': 1., 'cross_pair_weight': .5,
    'reference_head_nodes': None,
    'reference_regularization': 'weak full-node KL plus mean within-type KL; each weight 0.02',
    'TopK_specific_losses': False,
    'cycles': 30, 'epochs_per_cycle': 4, 'window': 10,
    'new_PPO_updates': 0, 'known_labels_in_training': False,
    'new_expression_data': False, 'manual_type_allocation': False,
    'implementation_sources': {'v10': sha(__file__), 'v7': sha(previous.__file__),
                               'harness': sha(harness.__file__)},
}
harness.CONFIG.clear()
harness.CONFIG.update(CONFIG)


class ConsensusRanker(previous.MultiScaleRanker):
    def __init__(self, legacy):
        # The inherited constructor needs an integer even though this variant
        # does not use a head-restricted reference loss.
        harness.CONFIG['reference_head_nodes'] = 0
        try:
            super().__init__(legacy)
        finally:
            harness.CONFIG['reference_head_nodes'] = None

    def teacher_losses(self, score):
        within, _ = super().teacher_losses(score)
        temperature = CONFIG['teacher_temperature']
        ref = F.log_softmax(self.base / temperature, 0)
        cur = F.log_softmax(score / temperature, 0)
        global_kl = (ref.exp() * (ref - cur)).sum().clamp_min(0) * temperature**2
        return within, global_kl


class SearchExamples(list):
    pass


def paired_target(values):
    """values: roots x matched plans. No independent-sample claim is made."""
    values = np.asarray(values, dtype=np.float64)
    differences = values[:, None, :] - values[None, :, :]
    mean = differences.mean(-1)
    absolute = np.abs(differences).mean(-1)
    reliability = np.abs(mean) / (absolute + 1e-6)
    return {'difference': mean, 'reliability': reliability,
            'common_contexts': np.ones_like(mean, dtype=np.int64)}


def global_target(cases, valid):
    """Pair-specific common support; missing entries are never imputed as zero.

    cases is contexts x roots x plans. The global pairwise objective approximates
    the export's initial/background balance; pair-specific common support means
    it is not an algebraic identity for all exported individual score differences.
    """
    cases = np.asarray(cases, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    assert cases.ndim == 3 and cases.shape[:2] == valid.shape
    assert valid[0].all(), 'Initial state must admit all shared candidates'
    contexts, roots, _ = cases.shape
    common = valid[:, :, None] & valid[:, None, :]
    weights = np.zeros(common.shape, dtype=np.float64)
    later_count = common[1:].sum(0)
    weights[0] = np.where(later_count > 0, .5, 1.)
    if contexts > 1:
        weights[1:] = .5 * common[1:] / np.maximum(later_count, 1)[None]
    # Zero weights cannot safely multiply NaN: remove missing values first.
    safe = np.where(valid[..., None], cases, 0.)
    differences = safe[:, :, None, :] - safe[:, None, :, :]
    mean = (differences.mean(-1) * weights).sum(0)
    absolute = (np.abs(differences).mean(-1) * weights).sum(0)
    support = common.sum(0)
    reliability = np.abs(mean) / (absolute + 1e-6) * support / contexts
    np.testing.assert_allclose(weights.sum(0), 1., atol=1e-12)
    np.testing.assert_allclose(mean, -mean.T, atol=1e-12)
    assert np.isfinite(mean).all() and np.isfinite(reliability).all()
    return {'difference': mean, 'reliability': reliability, 'common_contexts': support}


@torch.no_grad()
def matched_search(proposer, discovery, seed, cycle):
    data = proposer.graph.data
    adj = harness.sp.csr_matrix(data.adjacency.astype(np.float32))
    sim = Simulator(data)
    discovery.eval()
    raw = discovery.raw()
    final = discovery.components(raw)[0].cpu().numpy()
    order = np.lexsort((np.arange(data.nodes), -final))
    roots = stratified_roots(data, adj, discovery.contexts[0]['black'], order,
                             discovery.valid[0].cpu().numpy(), seed + cycle * 1000)
    assert len(roots) == 22 and len(set(roots)) == 22
    n_contexts = len(discovery.contexts)
    cases = np.full((n_contexts, len(roots), 3), np.nan)
    legal_matrix = np.zeros((n_contexts, len(roots)), dtype=bool)
    examples = SearchExamples()
    records = []
    total_calls = 0
    for j, context in enumerate(discovery.contexts):
        black = context['black']
        positions = np.flatnonzero(~black[roots])
        legal_matrix[j, positions] = True
        local_roots = [roots[int(i)] for i in positions]
        logits, _ = proposer(black)
        control_order = np.lexsort((np.arange(data.nodes), -logits[0].cpu().numpy()))
        plans = common_continuations(data, adj, black, roots, control_order,
                                     seed + 44000 + cycle * 10 + j)
        assert all(not (set(plan) & set(roots)) for plan in plans)
        baselines = []
        calls = 0
        for plan in plans:
            after, actual, gains = apply_sequence(sim, black, plan)
            calls += len(actual)
            baselines.append({'planned': plan, 'actual': actual, 'step_gains': gains,
                              'controlled': int(after.sum())})
        root_records = []
        means, stds = [], []
        for pos, node in zip(positions, local_roots):
            first, gain, _ = sim.transition(black, int(node))
            calls += 1
            delta = []
            root_cases = []
            for plan, baseline in zip(plans, baselines):
                after, actual, gains = apply_sequence(sim, first, plan)
                calls += len(actual)
                value = int(after.sum()) - baseline['controlled']
                delta.append(value)
                root_cases.append({'continuation_actual': actual, 'continuation_gains': gains,
                                   'controlled': int(after.sum()), 'delta': value})
            cases[j, pos] = delta
            means.append(float(np.mean(delta)))
            stds.append(float(np.std(delta)))
            root_records.append({'root': int(node), 'gain1': int(gain), 'cases': root_cases,
                                 'mean_delta': means[-1], 'std_delta': stds[-1]})
        assert calls <= 160
        if local_roots:
            target = paired_target(cases[j, positions])
            examples.append({'context_index': j, 'roots': local_roots,
                             'means': np.asarray(means), 'stds': np.asarray(stds),
                             'pair_count': int((target['difference'] > 1e-8).sum()),
                             'paired': target})
        records.append({'context': context['name'], 'context_index': j,
                        'controlled_before': int(black.sum()), 'roots': local_roots,
                        'skipped_controlled_roots': [int(roots[i]) for i in range(len(roots))
                                                    if i not in set(positions.tolist())],
                        'baselines': baselines, 'results': root_records,
                        'pair_count': int((np.array(means)[:, None] > np.array(means)[None, :] + 1e-8).sum()),
                        'simulation_calls': calls,
                        'root_type_counts': dict(zip(TYPES, np.bincount(data.true_types[local_roots], minlength=3).tolist()))})
        total_calls += calls
    target = global_target(cases, legal_matrix)
    examples.global_supervision = {'roots': roots, **target}
    global_record = {key: value.tolist() if isinstance(value, np.ndarray) else value
                     for key, value in examples.global_supervision.items()}
    global_record['positive_pairs'] = int((target['difference'] > 1e-8).sum())
    global_record['all_contexts_pair_fraction'] = float((target['common_contexts'] == n_contexts).mean())
    return examples, {'cycle': cycle, 'shared_roots': roots,
                      'simulation_calls': total_calls, 'contexts': records,
                      'global_supervision': global_record,
                      'pair_count': sum(e['pair_count'] for e in examples)}


def paired_loss(scores, example, net):
    roots = torch.as_tensor(example['roots'], device=scores.device)
    target = example.get('paired', example)
    difference = torch.as_tensor(target['difference'], dtype=scores.dtype, device=scores.device)
    reliability = torch.as_tensor(target['reliability'], dtype=scores.dtype, device=scores.device)
    selected_types = net.node_types[roots]
    positive = difference > 1e-8
    losses = F.softplus(-(scores[roots, None] - scores[None, roots]))
    within, cross = [], []
    for a in range(3):
        for b in range(3):
            mask = positive & (selected_types[:, None] == a) & (selected_types[None, :] == b)
            if bool(mask.any()):
                # Normalize by comparisons, preserving absolute reliability.
                # Dividing by sum(reliability) would cancel weak evidence.
                value = (losses[mask] * reliability[mask]).mean()
                (within if a == b else cross).append(value)
    zero = scores.sum() * 0
    same = torch.stack(within).mean() if within else zero
    other = torch.stack(cross).mean() if cross else zero
    return CONFIG['within_pair_weight'] * same + CONFIG['cross_pair_weight'] * other


class Trainer:
    def __init__(self, net):
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG['learning_rate'], eps=1e-5)
        self.steps = 0

    def update(self, examples):
        self.net.train()
        logs = []
        for _ in range(CONFIG['epochs_per_cycle']):
            for example in examples:
                raw = self.net.raw()
                final, correction, _ = self.net.components(raw)
                local = self.net.context_scores(example['context_index'], raw)
                local_loss = paired_loss(local, example, self.net)
                global_loss = paired_loss(final, examples.global_supervision, self.net)
                within_kl, full_kl = self.net.teacher_losses(final)
                penalty = correction.square().mean()
                loss = (CONFIG['local_search_weight'] * local_loss +
                        CONFIG['global_search_weight'] * global_loss +
                        CONFIG['within_teacher_weight'] * within_kl +
                        CONFIG['head_teacher_weight'] * full_kl + CONFIG['correction_l2'] * penalty)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite V10 loss')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                if not torch.isfinite(gradient):
                    raise FloatingPointError('Non-finite V10 gradient')
                self.optimizer.step()
                self.steps += 1
                logs.append({'loss': float(loss.detach()), 'local_pair_loss': float(local_loss.detach()),
                             'global_pair_loss': float(global_loss.detach()),
                             'teacher_kl': float(within_kl.detach()), 'global_reference_kl': float(full_kl.detach()),
                             'correction_l2': float(penalty.detach()), 'gradient': float(gradient)})
        return {**{k: float(np.mean([entry[k] for entry in logs])) for k in logs[0]},
                **self.net.gate_summary()}


def synthetic_checks():
    values = np.array([[3., 4., 5.], [1., 2., 3.]])
    target = paired_target(values)
    assert target['difference'][0, 1] == 2
    assert target['reliability'][0, 1] > .99
    inconsistent = paired_target(np.array([[5., 0., 4.], [0., 5., 0.]]))
    assert inconsistent['reliability'][0, 1] < .4
    # Initial prefers X by 1, both later contexts prefer Y by 3: global prefers Y.
    cases = np.array([[[5.] * 3, [4.] * 3], [[3.] * 3, [6.] * 3], [[4.] * 3, [7.] * 3]])
    valid = np.ones((3, 2), dtype=bool)
    global_case = global_target(cases, valid)
    assert global_case['difference'][0, 1] == -1
    missing = cases.copy()
    missing[1, 0] = np.nan
    valid[1, 0] = False
    masked = global_target(missing, valid)
    contaminated = missing.copy()
    contaminated[1, 0] = 1e12
    unchanged = global_target(contaminated, valid)
    np.testing.assert_array_equal(masked['difference'], unchanged['difference'])
    assert masked['common_contexts'][0, 1] == 2
    # No later common support: use initial observation, not an artificial zero.
    valid[2, 0] = False
    fallback = global_target(cases, valid)
    assert fallback['difference'][0, 1] == 1
    score = torch.tensor([0., 0.], requires_grad=True)
    loss = F.softplus(-(score[0] - score[1]))
    loss.backward()
    assert score.grad[0] < 0 and score.grad[1] > 0
    return {'matched_plan_difference': True, 'inconsistent_evidence_downweighted': True,
            'cross_context_preference_reversal': True, 'missing_not_zero_imputed': True,
            'initial_only_fallback': True, 'pair_loss_direction': True}


def check(graph, out):
    synthetic = synthetic_checks()
    proposer, net, background, provenance, refs = harness.build(graph, 2026)
    frozen = [copy.deepcopy(model.state_dict()) for model in refs]
    params = copy.deepcopy(net.state_dict())
    features = net.features.clone()
    for context in net.contexts:
        state = np.zeros(graph.data.nodes, dtype=bool)
        sim = Simulator(graph.data)
        for node in context['path']:
            assert not state[int(node)]
            state, _, _ = sim.transition(state, int(node))
        np.testing.assert_array_equal(state, context['black'])
    examples, record = matched_search(proposer, net, 2026, 1)
    global_example = examples.global_supervision
    # Directly retain derivative on the exact exported final-score tensor.
    raw = net.raw()
    final = net.components(raw)[0]
    final.retain_grad()
    loss = paired_loss(final, global_example, net)
    loss.backward()
    assert final.grad is not None and final.grad.abs().max() > 0
    grad_norm = float(final.grad.norm())
    named_grad = {name: float(p.grad.norm()) for name, p in net.named_parameters()
                  if p.grad is not None and float(p.grad.norm()) > 0}
    assert named_grad and all(p.grad is None for ref in refs for p in ref.parameters())
    assert not any(ref.training for ref in refs)
    net.zero_grad(set_to_none=True)
    global_optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG['learning_rate'], eps=1e-5)
    before = net.components()[0].detach().clone()
    initial_loss = float(paired_loss(before, global_example, net))
    for _ in range(4):
        current = net.components()[0]
        objective = paired_loss(current, global_example, net)
        global_optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        global_optimizer.step()
    after = net.components()[0].detach().clone()
    final_loss = float(paired_loss(after, global_example, net))
    assert final_loss < initial_loss and not torch.equal(before, after)
    # Restore before checking the complete local+global trainer.
    net.load_state_dict(params)
    trainer = Trainer(net)
    update = trainer.update(examples)
    assert torch.equal(features, net.features)
    assert any(not torch.equal(v, net.state_dict()[k]) for k, v in params.items())
    assert all(all(torch.equal(v, model.state_dict()[k]) for k, v in saved.items())
               for model, saved in zip(refs, frozen))
    assert record['simulation_calls'] <= 160 * len(net.contexts)
    assert all(not context['black'][root] for context, entry in zip(net.contexts, record['contexts'])
               for root in entry['roots'])
    report = {'passed': True, 'synthetic_checks': synthetic, 'all_backgrounds_reachable': True,
              'shared_candidates': len(record['shared_roots']), 'contexts': len(net.contexts),
              'simulation_calls': record['simulation_calls'],
              'global_positive_pairs': record['global_supervision']['positive_pairs'],
              'final_export_score_gradient_norm': grad_norm,
              'global_only_loss_before': initial_loss, 'global_only_loss_after': final_loss,
              'global_only_max_export_score_change': float((after - before).abs().max()),
              'global_loss_has_trainable_parameter_gradients': named_grad,
              'references_frozen_unchanged_no_gradients': True, 'cached_features_unchanged': True,
              'known_labels_loaded': False, 'new_PPO_updates': 0, 'update': update,
              'no_TopK_specific_reference_loss': True,
              'trainable_parameter_count': sum(p.numel() for p in net.parameters())}
    write_json(out / 'preflight_checks.json', report)
    write_json(out / 'preflight_search_record.json', record)
    harness.emit(report)


old_evaluate = previous.old_evaluate


def evaluate(data, scores, out):
    old_evaluate(data, scores, out)
    for filename in ['metrics_per_seed.csv', 'curves_per_seed.csv', 'metrics_mean_sd.csv',
                     'type_composition.csv', 'comparison_to_paper_estimates.csv',
                     'mean_precision_Top500_1000.csv']:
        path = out / filename
        frame = harness.pd.read_csv(path)
        if 'method' in frame:
            frame['method'] = frame.method.replace({'V5': 'V10'})
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    path = out / 'paired_hit_changes.csv'
    frame = harness.pd.read_csv(path).rename(columns={'V5': 'V10'})
    frame.to_csv(path, index=False, encoding='utf-8-sig')


harness.GlobalRanker = ConsensusRanker
harness.Trainer = Trainer
harness.matched_search = matched_search
harness.check = check
harness.evaluate_all = evaluate

if __name__ == '__main__':
    harness.main()
