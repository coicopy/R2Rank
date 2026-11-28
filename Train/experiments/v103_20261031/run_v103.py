"""V10.3: frozen V10.1 scores + zero-start consensus-anchored residual heads.

One label-free, precomputed simulation bank is reused by all five students.
Scoring states and simulation states have separate frozen feature caches.
"""
from pathlib import Path
import argparse, copy, hashlib, json, sys, time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/v102_20261031'))
import run_v102 as backgrounds
from run_v102 import previous, harness, np, torch, sha, write_json, TYPES
from rna_controlrank.data import Data
from rna_controlrank.graph_encoder import FullGraph
from rna_controlrank.environment import Simulator
from rna_controlrank.candidates import stratified_roots
from rna_controlrank.shared_rollout import apply_sequence, common_continuations

ranking = previous.parent
pd, nn, F = harness.pd, torch.nn, torch.nn.functional
SEEDS = list(range(2026, 2031))
CONFIG = {
    'version': 'V10.3 consensus-anchored incremental ranker',
    'seeds': SEEDS, 'bank_seed': 1031031, 'cycles': 30, 'window': 10,
    'learning_rate': 3e-4, 'epochs_per_cycle': 4,
    'local_search_weight': .5, 'global_search_weight': .5,
    'within_pair_weight': 1., 'cross_pair_weight': .5,
    'within_teacher_weight': .02, 'consensus_teacher_weight': .02,
    'correction_l2': .001, 'teacher_temperature': 2.,
    'old_score': 'float64 complete exported V10.1 score; not last checkpoint score',
    'initialization': 'zero output head and zero learned type offsets',
    'score_rule': 'old score + half initial correction + half legal old-background mean correction',
    'old_R_role': 'frozen trained encoder supplies 44-dimensional state features',
    'new_head': '47 -> 64 GELU -> 1; 44 frozen features + 3 prediction-derived features',
    'extra_features': ['standardized own old score', 'standardized old ensemble rank percentile',
                       'old rank-percentile standard deviation'],
    'full_consensus_regularization': 'KL of standardized full-node scores; teacher from all old five-model ranks',
    'simulation_contexts': [0., .2, .4, .6, .8],
    'scoring_contexts': 'the original five V10.1 contexts for each seed',
    'search': {'shared': 12, 'per_context': 22, 'plans': 3, 'continuation_steps': 2,
               'shared_pool': 'white in initial AND rotating later context',
               'proposal': 'frozen full-node V10.1 ensemble + structural + seeded random',
               'A_continuation': 'equal mean legal action probabilities of five frozen A models'},
    'same_simulation_questions_for_all_students': True,
    'shared_bank_not_adapted_to_student_scores': True,
    'frozen': ['A', 'B', 'V10.1 R', 'old score arrays', 'all feature caches', 'network'],
    'new_PPO_updates': 0, 'extra_expression_data': False,
    'known_labels_in_optimization': False, 'TopK_specific_training': False,
    'fusion': 'unchanged equal mean of five rank percentiles; raw score mean secondary',
    'export': 'old float64 score + last-ten-cycle mean residual, preserving the zero identity',
}


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def model_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fuse(scores):
    n = len(scores[0]); ids = np.arange(n)
    values = []
    for score in scores:
        order = np.lexsort((ids, -score))
        p = np.empty(n); p[order] = np.linspace(1, 0, n); values.append(p)
    value = np.mean(values, axis=0)
    return value, np.lexsort((ids, -value))


def read_old_predictions(data):
    scores, orders, sources = {}, {}, {}
    for seed in SEEDS:
        path = ROOT/f'results/v101_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        frame = pd.read_csv(path, usecols=['rank', 'compact_id', 'rna_name', 'ranking_score'])
        orders[seed] = frame.sort_values('rank').compact_id.to_numpy()
        frame = frame.sort_values('compact_id')
        np.testing.assert_array_equal(frame.compact_id, np.arange(data.nodes))
        np.testing.assert_array_equal(frame.rna_name, data.mapping.rna_name)
        scores[seed] = frame.ranking_score.to_numpy(dtype=np.float64)
        sources[str(path)] = sha(path)
    percentile, order = fuse([scores[seed] for seed in SEEDS])
    expected_path = ROOT/'results/v101_20261031_comparison/V10.1_rank_percentile_mean_ranking.csv'
    expected = pd.read_csv(expected_path, usecols=['rank', 'compact_id']).sort_values('rank')
    np.testing.assert_array_equal(order, expected.compact_id)
    ranks = []
    for seed in SEEDS:
        o = orders[seed]; p = np.empty(data.nodes); p[o] = np.linspace(1, 0, data.nodes); ranks.append(p)
    return scores, orders, percentile, np.std(ranks, axis=0, ddof=1), sources


def make_shared_contexts(data):
    return backgrounds.make_contexts(data, np.array([], dtype=int), CONFIG['bank_seed'])


def shared_roots(data, adj, black, order, seed):
    # black is the rotating later background; every returned root is also
    # legal at the all-white initial background. No protected TopK prefix.
    proposals = stratified_roots(data, adj, black, order, ~black, seed)
    grouped = [[node for node in proposals if data.true_types[node] == typ] for typ in range(3)]
    chosen, counts = [], []
    for group in grouped:
        count = min(4, len(group)); chosen.extend(group[:count]); counts.append(count)
    priority = [(seed+i) % 3 for i in range(3)]
    while len(chosen) < 12:
        available = [t for t in priority if counts[t] < len(grouped[t])]
        assert available
        t = min(available, key=lambda t: counts[t])
        chosen.append(grouped[t][counts[t]]); counts[t] += 1
    assert len(set(chosen)) == 12 and not black[chosen].any()
    return chosen


@torch.no_grad()
def generate_bank(data, contexts, references_a, teacher, out):
    adj = harness.sp.csr_matrix(data.adjacency.astype(np.float32))
    sim = Simulator(data)
    ids = np.arange(data.nodes); order = np.lexsort((ids, -teacher))
    continuation_orders = []
    for context in contexts:
        probabilities = []
        for model in references_a:
            logits, _ = model(context['black'])
            probabilities.append(torch.softmax(logits, 1)[0].cpu().numpy())
        probability = np.mean(probabilities, axis=0)
        continuation_orders.append(np.lexsort((ids, -probability)))
    records, question_hashes, coverage = [], [], set()
    for cycle in range(1, CONFIG['cycles']+1):
        focus = 1+(cycle-1) % 4
        shared = shared_roots(data, adj, contexts[focus]['black'], order,
                              CONFIG['bank_seed']+cycle*1000)
        index = {node: i for i, node in enumerate(shared)}
        cases = np.full((5, 12, 3), np.nan); valid = np.zeros((5, 12), dtype=bool)
        context_records, calls_total = [], 0
        for j, context in enumerate(contexts):
            black = context['black']
            roots, retained = previous.context_candidates(data, adj, black, order, shared,
                CONFIG['bank_seed']+cycle*1000+j+90871)
            assert len(roots) == 22 and not black[roots].any()
            coverage.update(roots)
            excluded = sorted(set(roots) | set(shared))
            plans = common_continuations(data, adj, black, excluded, continuation_orders[j],
                                          CONFIG['bank_seed']+44000+cycle*10+j)
            assert all(not (set(plan) & set(excluded)) for plan in plans)
            baselines, calls, root_records, delta_values = [], 0, [], []
            for plan in plans:
                after, actual, gains = apply_sequence(sim, black, plan)
                calls += len(actual)
                baselines.append({'planned': plan, 'actual': actual, 'step_gains': gains,
                                  'controlled': int(after.sum())})
            for node in roots:
                first, gain, _ = sim.transition(black, int(node)); calls += 1
                delta, root_cases = [], []
                for plan, baseline in zip(plans, baselines):
                    after, actual, gains = apply_sequence(sim, first, plan); calls += len(actual)
                    value = int(after.sum())-baseline['controlled']; delta.append(value)
                    root_cases.append({'delta': value, 'controlled': int(after.sum()),
                                       'continuation_actual': actual, 'continuation_gains': gains})
                delta_values.append(delta)
                root_records.append({'root': int(node), 'gain1': int(gain), 'cases': root_cases,
                    'mean_delta': float(np.mean(delta)), 'std_delta': float(np.std(delta))})
                if node in index:
                    cases[j, index[node]] = delta; valid[j, index[node]] = True
            target = ranking.paired_target(delta_values)
            assert calls <= 160
            context_records.append({'context_index': j, 'context': context['name'],
                'state_sha256': array_hash(black), 'controlled_before': int(black.sum()),
                'roots': roots, 'legal_shared_roots': retained, 'baselines': baselines,
                'results': root_records, 'simulation_calls': calls,
                'target': {key: value.tolist() for key, value in target.items()}})
            calls_total += calls
        target = ranking.global_target(cases, valid)
        assert (target['common_contexts'] >= 2).all()
        record = {'cycle': cycle, 'focus_context': focus, 'shared_roots': shared,
                  'contexts': context_records, 'simulation_calls': calls_total,
                  'global_supervision': {'roots': shared, **{key: value.tolist() for key, value in target.items()}}}
        encoded = json.dumps(record, sort_keys=True, separators=(',', ':'))
        question_hashes.append(hashlib.sha256(encoded.encode()).hexdigest())
        records.append(record)
    bank_path = out/'questions.jsonl'
    bank_path.write_text('\n'.join(json.dumps(r, sort_keys=True, separators=(',', ':')) for r in records)+'\n', encoding='utf-8')
    manifest = {'bank_seed': CONFIG['bank_seed'], 'cycles': len(records), 'question_sha256': question_hashes,
        'asset_sha256': data.asset_sha256,
        'bank_sha256': sha(bank_path), 'unique_simulator_action_calls': sum(r['simulation_calls'] for r in records),
        'unique_candidate_RNAs': len(coverage), 'same_bank_for_five_students': True,
        'labels_used': False, 'all_shared_pairs_have_two_or_more_contexts': True,
        'contexts_sha256': [array_hash(c['black']) for c in contexts]}
    write_json(out/'manifest.json', manifest)
    return records, manifest


def zscore(value):
    return (value-value.mean())/value.std(unbiased=False).clamp_min(1e-6)


class IncrementRanker(nn.Module):
    def __init__(self, graph, seed, old_score, teacher, disagreement, score_features, sim_features,
                 score_contexts, sim_contexts):
        super().__init__(); self.graph = graph; self.seed = seed
        self.score_contexts, self.sim_contexts = score_contexts, sim_contexts
        self.register_buffer('base', torch.as_tensor(old_score, dtype=torch.float64, device=graph.device))
        self.register_buffer('teacher', torch.as_tensor(teacher, dtype=torch.float64, device=graph.device))
        self.register_buffer('node_types', torch.as_tensor(graph.data.true_types, device=graph.device), persistent=False)
        auxiliary = np.column_stack([(old_score-old_score.mean())/max(old_score.std(), 1e-6),
                                      (teacher-teacher.mean())/max(teacher.std(), 1e-6), disagreement]).astype(np.float32)
        aux = torch.as_tensor(auxiliary, device=graph.device)[None].expand(5, -1, -1)
        self.register_buffer('score_features', torch.cat([score_features, aux], -1).detach(), persistent=False)
        self.register_buffer('sim_features', torch.cat([sim_features, aux], -1).detach(), persistent=False)
        self.register_buffer('score_valid', torch.as_tensor(np.stack([~c['black'] for c in score_contexts]), device=graph.device), persistent=False)
        self.register_buffer('sim_valid', torch.as_tensor(np.stack([~c['black'] for c in sim_contexts]), device=graph.device), persistent=False)
        harness.seed_all(seed)
        self.head = nn.Sequential(nn.Linear(47, 64), nn.GELU(), nn.Linear(64, 1)).to(graph.device)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.type_bias = nn.Parameter(torch.zeros(3, device=graph.device))

    def centered(self, features, valid):
        raw = self.head(features).squeeze(-1)
        result = torch.zeros_like(raw)
        for _, ids in self.graph.ids.items():
            legal = valid[:, ids]; count = legal.sum(1, keepdim=True)
            mean = (raw[:, ids]*legal).sum(1, keepdim=True)/count.clamp_min(1)
            result[:, ids] = torch.where(count > 0, raw[:, ids]-mean, torch.zeros_like(raw[:, ids]))
        return result.to(torch.float64)

    def outputs(self):
        old = self.centered(self.score_features, self.score_valid)
        count = self.score_valid[1:].sum(0)
        background = (old[1:]*self.score_valid[1:]).sum(0)/count.clamp_min(1)
        background = torch.where(count > 0, background, torch.zeros_like(background))
        bias = (self.type_bias-self.type_bias.mean())[self.node_types].to(torch.float64)
        delta = .5*old[0]+.5*background+bias
        local = self.base[None]+self.centered(self.sim_features, self.sim_valid)+bias[None]
        return self.base+delta, local, delta

    def teacher_losses(self, final):
        temperature = CONFIG['teacher_temperature']; terms = []
        for _, ids in self.graph.ids.items():
            p = F.log_softmax(self.base[ids]/temperature, 0)
            q = F.log_softmax(final[ids]/temperature, 0)
            terms.append((p.exp()*(p-q)).sum().clamp_min(0)*temperature**2)
        # Standardization fixes the arbitrary scale difference between ordinal
        # consensus and raw model scores; it uses all nodes, no labels or TopK.
        p = F.log_softmax(zscore(self.teacher)/temperature, 0)
        q = F.log_softmax(zscore(final)/temperature, 0)
        full = (p.exp()*(p-q)).sum().clamp_min(0)*temperature**2
        return torch.stack(terms).mean(), full


def examples(record):
    result = ranking.SearchExamples()
    for context in record['contexts']:
        result.append({'context_index': context['context_index'], 'roots': context['roots'],
                       'paired': {key: np.asarray(value) for key, value in context['target'].items()}})
    result.global_supervision = {key: np.asarray(value) if key != 'roots' else value
                                 for key, value in record['global_supervision'].items()}
    return result


class Trainer:
    def __init__(self, net):
        self.net = net; self.steps = 0
        self.optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG['learning_rate'], eps=1e-5)

    def update(self, record):
        batch = examples(record); logs = []; self.net.train()
        for _ in range(CONFIG['epochs_per_cycle']):
            for e in batch:
                final, local, delta = self.net.outputs()
                local_loss = ranking.paired_loss(local[e['context_index']], e, self.net)
                global_loss = ranking.paired_loss(final, batch.global_supervision, self.net)
                within, consensus = self.net.teacher_losses(final)
                penalty = delta.square().mean()
                loss = (.5*local_loss+.5*global_loss+.02*within+.02*consensus+.001*penalty)
                assert torch.isfinite(loss)
                self.optimizer.zero_grad(set_to_none=True); loss.backward()
                gradient = nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                assert torch.isfinite(gradient)
                self.optimizer.step(); self.steps += 1
                logs.append({'loss': float(loss.detach()), 'local_pair_loss': float(local_loss.detach()),
                    'global_pair_loss': float(global_loss.detach()), 'within_reference_KL': float(within.detach()),
                    'full_consensus_KL': float(consensus.detach()), 'delta_l2': float(penalty.detach()),
                    'gradient': float(gradient)})
        return {key: float(np.mean([r[key] for r in logs])) for key in logs[0]}


def prepare(graph, out, bank_source=None):
    old_scores, old_orders, teacher, disagreement, sources = read_old_predictions(graph.data)
    sim_contexts, sim_report = make_shared_contexts(graph.data)
    write_json(out/'shared_contexts.json', sim_report)
    for context in sim_contexts:
        state = np.zeros(graph.data.nodes, dtype=bool); sim = Simulator(graph.data)
        for node in context['path']:
            assert not state[node]; state, _, _ = sim.transition(state, node)
        np.testing.assert_array_equal(state, context['black'])
        assert not state.all() and (~state).sum() >= 22
    frozen, nets, bundles = [], {}, {}
    for seed in SEEDS:
        bundle = backgrounds.build_with_contexts(graph, seed, backgrounds.OLD_CONTEXTS)
        path = ROOT/f'results/v101_20261031_five_seeds/seed{seed}/checkpoint.pt'
        saved = torch.load(path, map_location=graph.device, weights_only=True)
        assert saved['seed'] == seed and saved['asset_sha256'] == graph.data.asset_sha256
        bundle[1].load_state_dict(saved['model']); bundle[1].eval(); bundle[1].requires_grad_(False)
        for model in [bundle[1], *bundle[-1]]: frozen.append((model, model_hash(model)))
        sources[str(path)] = sha(path); bundles[seed] = bundle
    out_bank = out/'shared_bank'; out_bank.mkdir()
    if bank_source is None:
        records, bank = generate_bank(graph.data, sim_contexts, [bundles[s][0] for s in SEEDS], teacher, out_bank)
    else:
        # Reuse the exact preflight-validated questions, including any tied
        # frozen-policy proposal order, instead of rebuilding them on the GPU.
        bank = json.loads((bank_source/'manifest.json').read_text(encoding='utf-8'))
        encoded = (bank_source/'questions.jsonl').read_bytes()
        assert hashlib.sha256(encoded).hexdigest() == bank['bank_sha256']
        assert bank['asset_sha256'] == graph.data.asset_sha256
        assert bank['contexts_sha256'] == [array_hash(c['black']) for c in sim_contexts]
        (out_bank/'questions.jsonl').write_bytes(encoded)
        write_json(out_bank/'manifest.json', bank)
        records = [json.loads(line) for line in encoded.decode('utf-8').splitlines()]
    for seed in SEEDS:
        bundle = bundles[seed]
        fixed_generator = lambda data, anchor, requested_seed: (sim_contexts, sim_report)
        simulation = backgrounds.build_with_contexts(graph, seed, fixed_generator)
        simulation[1].load_state_dict(bundle[1].state_dict())
        simulation[1].eval(); simulation[1].requires_grad_(False)
        for model in [simulation[1], *simulation[-1]]: frozen.append((model, model_hash(model)))
        with torch.no_grad():
            score_features = bundle[1].encode()[0].detach()
            sim_features = simulation[1].encode()[0].detach()
        assert torch.isfinite(score_features).all() and torch.isfinite(sim_features).all()
        nets[seed] = IncrementRanker(graph, seed, old_scores[seed], teacher, disagreement,
                                     score_features, sim_features, bundle[1].contexts, sim_contexts)
        assert np.array_equal(nets[seed].outputs()[0].detach().cpu().numpy(), old_scores[seed])
        assert [array_hash(c['black']) for c in nets[seed].sim_contexts] == bank['contexts_sha256']
        assert array_hash(nets[seed].score_features.cpu().numpy()) != array_hash(nets[seed].sim_features.cpu().numpy())
    write_json(out/'frozen_sources.json', sources)
    return nets, records, bank, frozen, old_scores, old_orders, sources


def assert_frozen(frozen, sources):
    assert all(model_hash(model) == expected for model, expected in frozen)
    assert all(sha(path) == value for path, value in sources.items())
    assert all(not p.requires_grad and p.grad is None for model, _ in frozen for p in model.parameters())


def check(graph, out, prepared):
    nets, records, bank, frozen, old_scores, old_orders, sources = prepared
    zero_scores = []
    for seed, net in nets.items():
        score, _, delta = net.outputs(); score = score.detach().cpu().numpy()
        assert np.count_nonzero(delta.detach().cpu().numpy()) == 0
        np.testing.assert_array_equal(score, old_scores[seed])
        np.testing.assert_array_equal(np.lexsort((np.arange(len(score)), -score)), old_orders[seed])
        zero_scores.append(score)
    _, zero_order = fuse(zero_scores)
    expected_path = ROOT/'results/v101_20261031_comparison/V10.1_rank_percentile_mean_ranking.csv'
    expected = pd.read_csv(expected_path, usecols=['rank', 'compact_id']).sort_values('rank')
    np.testing.assert_array_equal(zero_order, expected.compact_id)
    np.savez_compressed(out/'zero_corrections_scores.npz', **{f'seed{s}': old_scores[s] for s in SEEDS})
    net = nets[2026]; snapshot = copy.deepcopy(net.state_dict())
    final, _, _ = net.outputs(); final.retain_grad()
    loss = ranking.paired_loss(final, examples(records[0]).global_supervision, net)
    loss.backward(); assert final.grad is not None and final.grad.abs().max() > 0
    grad_norm = float(final.grad.norm()); net.zero_grad(set_to_none=True)
    before = float(loss.detach()); optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG['learning_rate'], eps=1e-5)
    for _ in range(4):
        loss = ranking.paired_loss(net.outputs()[0], examples(records[0]).global_supervision, net)
        optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); optimizer.step()
    after = float(ranking.paired_loss(net.outputs()[0], examples(records[0]).global_supervision, net).detach())
    assert after < before
    net.load_state_dict(snapshot)
    features = (net.score_features.clone(), net.sim_features.clone())
    trainer = Trainer(net); trainer.update(records[0])
    assert any(not torch.equal(value, net.state_dict()[name]) for name, value in snapshot.items())
    assert torch.equal(features[0], net.score_features) and torch.equal(features[1], net.sim_features)
    assert_frozen(frozen, sources)
    # Evaluation is ONLY for verifying the explicitly requested zero baseline.
    # These labels are not passed to the ranker, bank generator or optimizer.
    from rna_controlrank.evaluation import load_labels
    y = load_labels(graph.data); hits = np.cumsum(y[zero_order[:1000]])
    curve = pd.read_csv(ROOT/'results/v101_20261031_comparison/curves.csv')
    old = curve[(curve.method == 'V10.1') & (curve.aggregation == 'rank_percentile_mean') & (curve.scope == 'all')].sort_values('top_k')
    np.testing.assert_array_equal(hits, old.hits)
    precision = float(np.mean(hits[499:]/np.arange(500, 1001)))
    assert hits[-1] == 417
    result = {'passed': True, 'zero_scores_bitwise_equal_all_five': True,
        'zero_single_seed_rankings_equal_all_nodes': True, 'zero_ensemble_ranking_equal_all_nodes': True,
        'zero_all_TopK_hits_equal_original': True, 'zero_hits_500': int(hits[499]),
        'zero_hits_900': int(hits[899]), 'zero_hits_1000': int(hits[999]),
        'zero_tail_precision': precision, 'final_score_gradient_norm': grad_norm,
        'global_loss_before': before, 'global_loss_after_four_updates': after,
        'same_simulation_bank_for_five': True, 'shared_bank_sha256': bank['bank_sha256'],
        'question_cycles': len(records), 'candidate_coverage': bank['unique_candidate_RNAs'],
        'simulation_states_replayed_exactly': True, 'simulation_and_score_features_distinct': True,
        'A_B_and_old_R_frozen_unchanged': True,
        'labels_used_only_for_zero_verification_at_end': True, 'labels_in_training': False,
        'trainable_parameters': sum(p.numel() for p in net.parameters())}
    write_json(out/'preflight_checks.json', result); harness.emit(result)


def train_one(net, records, bank, frozen, sources, out):
    out.mkdir(); trainer = Trainer(net)
    seed = net.seed
    write_json(out/'config.json', {**CONFIG, 'seed': seed, 'shared_bank_sha256': bank['bank_sha256']})
    write_json(out/'background_contexts.json', {'contexts': [
        {'name': c['name'], 'controlled': int(c['black'].sum()), 'path': c['path']} for c in net.score_contexts],
        'simulation_contexts': [{'name': c['name'], 'controlled': int(c['black'].sum()), 'path': c['path']}
                                for c in net.sim_contexts]})
    cached = (array_hash(net.score_features.cpu().numpy()), array_hash(net.sim_features.cpu().numpy()))
    np.savez_compressed(out/'frozen_features.npz', scoring=net.score_features.cpu().numpy(), simulation=net.sim_features.cpu().numpy())
    selected = []; start = time.perf_counter()
    if net.graph.device.type == 'cuda': torch.cuda.reset_peak_memory_stats(net.graph.device)
    with (out/'training_log.jsonl').open('w', encoding='utf-8') as log:
        for record, question_hash in zip(records, bank['question_sha256']):
            encoded = json.dumps(record, sort_keys=True, separators=(',', ':'))
            assert hashlib.sha256(encoded.encode()).hexdigest() == question_hash
            cycle = record['cycle']; update = trainer.update(record)
            with torch.no_grad(): score, _, delta = net.outputs()
            if cycle > CONFIG['cycles']-CONFIG['window']: selected.append(delta.cpu().numpy().copy())
            log.write(json.dumps({'seed': seed, 'cycle': cycle, 'question_sha256': question_hash,
                'question_bank_sha256': bank['bank_sha256'], 'simulation_calls': record['simulation_calls'],
                'global_positive_pairs': int((np.asarray(record['global_supervision']['difference']) > 1e-8).sum()),
                'update': update})+'\n'); log.flush()
            if cycle % 5 == 0:
                progress = {'seed': seed, 'cycle': cycle, 'loss': update['loss'],
                    'maximum_correction': float(delta.abs().max()), 'seconds': time.perf_counter()-start}
                write_json(out/'progress.json', progress); harness.emit(progress)
    correction = np.mean(selected, axis=0)
    score = net.base.cpu().numpy()+correction
    np.savez(out/'final_components.npz', score=score, correction=correction, base=net.base.cpu().numpy())
    torch.save({'model': net.state_dict(), 'config': CONFIG, 'seed': seed,
                'asset_sha256': net.graph.data.asset_sha256, 'shared_bank_sha256': bank['bank_sha256']}, out/'checkpoint.pt')
    assert cached == (array_hash(net.score_features.cpu().numpy()), array_hash(net.sim_features.cpu().numpy()))
    assert_frozen(frozen, sources)
    summary = {'seed': seed, 'cycles': CONFIG['cycles'], 'optimizer_steps': trainer.steps,
        'seconds': time.perf_counter()-start, 'simulation_calls_consumed': bank['unique_simulator_action_calls'],
        'simulations_physically_reused_not_rerun_for_each_student': True,
        'shared_bank_sha256': bank['bank_sha256'], 'frozen_references_and_features_unchanged': True,
        'known_labels_loaded_during_training': False,
        'peak_gpu_allocated_GiB': torch.cuda.max_memory_allocated()/1024**3 if net.graph.device.type == 'cuda' else None}
    write_json(out/'training_summary.json', summary)
    return score


def evaluate(data, scores, out):
    ranking.old_evaluate(data, scores, out)
    for filename in ['metrics_per_seed.csv', 'curves_per_seed.csv', 'metrics_mean_sd.csv',
                     'type_composition.csv', 'comparison_to_paper_estimates.csv', 'mean_precision_Top500_1000.csv']:
        path = out/filename; frame = pd.read_csv(path)
        if 'method' in frame: frame['method'] = frame.method.replace({'V5': 'V10.3'})
        frame.to_csv(path, index=False, encoding='utf-8-sig')
    path = out/'paired_hit_changes.csv'
    pd.read_csv(path).rename(columns={'V5': 'V10.3'}).to_csv(path, index=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--mode', choices=['check', 'train'], required=True)
    parser.add_argument('--out', type=Path, required=True); args = parser.parse_args()
    if args.mode == 'train':
        report = json.loads((ROOT/'results/v103_20261031_preflight/preflight_checks.json').read_text())
        assert report['passed'] and report['zero_scores_bitwise_equal_all_five']
    args.out.mkdir(parents=True, exist_ok=False); torch.set_num_threads(4)
    before = harness.preserved_hashes()
    write_json(args.out/'preserved_inputs_before.json', before)
    write_json(args.out/'protocol.json', {**CONFIG, 'mode': args.mode, 'script_sha256': sha(__file__),
        'old_results_not_overwritten': True, 'status': 'exploratory test on previously inspected benchmark'})
    graph = FullGraph(Data('cuda:0' if torch.cuda.is_available() else 'cpu'))
    prepared = prepare(graph, args.out,
        ROOT/'results/v103_20261031_preflight/shared_bank' if args.mode == 'train' else None)
    if args.mode == 'check': check(graph, args.out, prepared)
    else:
        nets, records, bank, frozen, _, _, sources = prepared
        bank_path = args.out/'shared_bank/questions.jsonl'
        scores = {seed: train_one(nets[seed], records, bank, frozen, sources, args.out/f'seed{seed}') for seed in SEEDS}
        assert sha(bank_path) == bank['bank_sha256']
        assert_frozen(frozen, sources)
        evaluate(graph.data, scores, args.out)
    after = harness.preserved_hashes(); assert before == after
    write_json(args.out/'preservation_checks.json', {'passed': True,
        'old_files_unchanged': len(before), 'no_input_changes': True})


if __name__ == '__main__': main()
