"""训练参考B：类型概率下界、类内保留及搜索辅助。"""
from .runtime import *
import argparse
from datetime import datetime
from .data import Data
from .environment import Simulator
from .graph_encoder import FullGraph,HGTControlPolicy
from .policy import *
from .ppo import *
from .initialization import *
from .trajectories import new_cursor,advance_trajectory
from .backgrounds import make_contexts
from .candidates import search_examples,export_components,aggregate_components
from .evaluation import evaluate_policy
evaluate=evaluate_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--short-count', type=int, default=8)
    p.add_argument('--short-length', type=int, default=64)
    p.add_argument('--warmup-episodes', type=int, default=5)
    p.add_argument('--rollout', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--ppo-epochs', type=int, default=4)
    p.add_argument('--resume', type=Path)
    a = p.parse_args()
    assert a.episodes >= 1 and a.short_count > 0 and (a.short_length > 1)
    a.out.mkdir(parents=True, exist_ok=bool(a.resume))
    torch.set_num_threads(4)
    seed_all(a.seed)
    data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = FullGraph(data)
    net = ReferenceBPolicy(graph).to(data.device)
    teacher, anchor, provenance = initialize_reference_b(net, a.seed)
    teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
    frozen = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith(('type_head.', 'critic.', 'ranking_head.'))}
    ppo = ReferenceBPPO(net, teacher, batch_size=a.batch_size, epochs=a.ppo_epochs, seed=a.seed)
    contexts, background = make_contexts(data, anchor, a.seed)
    env = Simulator(data)
    cursor = new_cursor()
    snapshots = []
    search_calls = 0
    rank_steps = 0
    search_pairs = 0
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update({'created_at_local': datetime.now().isoformat(), 'architecture': 'full HGT + constrained independent type gate + within actors + PPO + conditional retention + context residual ranker + finite search supervision', 'provenance': provenance, 'prior_complete_episodes': 40, 'gamma': 0.99, 'gae_lambda': 0.95, 'clip': 0.2, 'epsilon_uniform_mixture': EPSILON, 'minimum_type_probability_when_three_active': EPSILON / 3, 'early_uniform_KL_coefficient': EARLY_KL, 'early_coverage_threshold': EARLY_COVERAGE, 'type_entropy_coefficient': 0.05, 'within_entropy_coefficient': 0.01, 'conditional_reference_KL_coefficient': 0.05, 'rank_loss_coefficient': RANK_WEIGHT, 'rank_aux_reference_KL_coefficient': 0.05, 'rank_epochs_per_cycle': RANK_EPOCHS, 'rank_residual_bound': RESIDUAL_BOUND, 'ranking_window': WINDOW, 'search': {'roots': 22, 'continuation': 8, 'beam': 2, 'depth': 3, 'max_contexts_per_cycle': 5, 'max_calls_per_cycle': 2750, 'initial_scope': 'anchor500', 'background_scope': 'outside_anchor500', 'ties': 'skip equal-gain pairs'}, 'reward': 'unchanged actual newly controlled /10', 'learning_rates': {'gate_warmup': 0.0003, 'joint': 0.0001}, 'PPO_only_own_policy_trajectories': True, 'search_actions_not_in_PPO_GAE': True, 'ranker_updates': '4 epochs over non-tied context examples at each completed cycle; shared HGT changes only in joint stage', 'ranking': 'fixed last10: log(mean safe probability)+mean bounded residual; anchor initial residual, outside legal background residual', 'known_labels_training': False, 'external_expression': False, 'no_ablation': True, 'asset_sha256': data.asset_sha256, 'original_source_sha256': data.source_sha256, 'implementation_sha256': source_hashes()})
    prior_seconds = 0.0
    if a.resume:
        saved = torch.load(a.resume, map_location=data.device, weights_only=True)
        old = saved['training_config']
        for key in ['seed', 'episodes', 'short_count', 'short_length', 'warmup_episodes', 'rollout', 'batch_size', 'ppo_epochs', 'provenance', 'implementation_sha256']:
            assert config[key] == old[key], key
        net.load_state_dict(saved['model'])
        ppo.optimizer.load_state_dict(saved['optimizer'])
        ppo.updates = saved['optimizer_updates']
        progress = saved['progress']
        cursor = progress['cursor']
        snapshots = progress['snapshots']
        search_calls = progress['search_calls']
        rank_steps = progress['rank_steps']
        search_pairs = progress['search_pairs']
        prior_seconds = progress['elapsed_seconds']
        env.black = saved['environment_black'].cpu().numpy().copy()
        restore_rng(saved['rng'], ppo)
        config = old
        for filename, key, limit in [('training_trace.jsonl', 'step', cursor['steps']), ('ppo_updates.jsonl', 'step', cursor['steps']), ('search_supervision.jsonl', 'cycle', len(snapshots))]:
            path = a.out / filename
            if path.exists():
                lines = [line for line in path.read_text().splitlines() if json.loads(line)[key] <= limit]
                path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    write_json(a.out / 'config.json', config)
    write_json(a.out / 'graph_manifest.json', graph.manifest)
    write_json(a.out / 'background_contexts.json', background)
    np.save(a.out / 'historical_candidates.npy', anchor)
    write_json(a.out / 'status.json', {'status': 'running', 'seed': a.seed})
    start = time.perf_counter()
    buffer = blank_rollout()
    if data.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(data.device)
    try:
        with (a.out / 'training_trace.jsonl').open('a') as trace, (a.out / 'ppo_updates.jsonl').open('a') as updates, (a.out / 'search_supervision.jsonl').open('a') as searchlog:
            while cursor['phase'] != 'finished':
                stage = 'gate_warmup' if cursor['cycle'] <= a.warmup_episodes else 'joint'
                if ppo.stage != stage:
                    ppo.set_stage(stage)
                black = env.black.copy()
                net.eval()
                if cursor['trajectory_actions'] == 0:
                    assert not black.any()
                    cursor['initial_state_visits'] += 1
                node, lp, value = net.act(black, sample=True)
                group, local = data.memberships[node][0]
                reward, _, done = env.step(group, local)
                for key, item in zip(buffer, [black, node, lp, value, reward / 10.0, done]):
                    buffer[key].append(item)
                cursor['steps'] += 1
                cursor[cursor['phase'] + '_steps'] += 1
                cursor['trajectory_actions'] += 1
                cut = done or (cursor['phase'] == 'short' and cursor['trajectory_actions'] == a.short_length)
                event = {'step': cursor['steps'], 'kind': cursor['phase'], 'cycle': cursor['cycle'], 'short_index': cursor['short_index'], 'trajectory_id': cursor['trajectory_id'], 'trajectory_step': cursor['trajectory_actions'], 'node': node, 'group': group, 'local': local, 'reward': reward, 'controlled': int(env.black.sum()), 'done': done, 'reset_boundary': cut, 'truncated': bool(cut and (not done)), 'old_log_prob': lp, 'old_scaled_value': value, 'stage': stage}
                trace.write(json.dumps(event) + '\n')
                if len(buffer['states']) >= a.rollout or cut:
                    next_value = 0.0 if done else net.act(env.black, sample=False)[2]
                    kind = cursor['phase']
                    trajectory_id = cursor['trajectory_id']
                    info = ppo.update(buffer, next_value)
                    cursor['rollouts'] += 1
                    updates.write(json.dumps({'rollout': cursor['rollouts'], 'step': cursor['steps'], 'kind': kind, 'trajectory_id': trajectory_id, 'bootstrap_value': next_value, 'true_terminal': done, 'reset_boundary': cut, **info}) + '\n')
                    updates.flush()
                    buffer = blank_rollout()
                    cycle_finished = False
                    if cut:
                        record, cycle_finished = advance_trajectory(cursor, env, done, a.short_count, a.episodes)
                        if kind == 'full':
                            emit({'phase': 'full_episode_complete', 'seed': a.seed, **record})
                    if cycle_finished:
                        cycle = len(cursor['full_episodes'])
                        live_before = env.black.copy()
                        examples, search = search_examples(net, contexts, anchor, a.seed, cycle)
                        aux = ppo.rank_update(examples)
                        search_calls += search['simulation_calls']
                        search_pairs += search['pair_count']
                        rank_steps += aux['rank_optimizer_steps']
                        searchlog.write(json.dumps({**search, 'update': aux}) + '\n')
                        searchlog.flush()
                        assert np.array_equal(env.black, live_before)
                        components = export_components(net, contexts)
                        np.savez(a.out / f'ranking_components_cycle{cycle:03d}.npz', **components)
                        torch.save({'model': net.state_dict(), 'cycle': cycle, 'asset_sha256': data.asset_sha256}, a.out / f'model_cycle{cycle:03d}.pt')
                        snapshot = {'cycle': cycle, 'step': cursor['steps'], 'type_probabilities': dict(zip(TYPES, components['type_probability'].tolist())), 'search_calls': search['simulation_calls'], 'ranking_pairs': search['pair_count'], 'rank_update': aux}
                        snapshots.append(snapshot)
                        write_json(a.out / 'unlabelled_ranking_diagnostics.json', snapshots)
                        emit({'phase': 'cycle_and_search_complete', 'seed': a.seed, **snapshot})
                    if stage == 'gate_warmup':
                        assert all((torch.equal(v, net.state_dict()[k]) for k, v in frozen.items()))
                    elapsed = prior_seconds + time.perf_counter() - start
                    progress = {'phase': cursor['phase'], 'seed': a.seed, 'step': cursor['steps'], 'completed_episodes': len(cursor['full_episodes']), 'target_episodes': a.episodes, 'completed_shorts': len(cursor['short_trajectories']), 'target_shorts': a.episodes * a.short_count, 'initial_state_visits': cursor['initial_state_visits'], 'cycle': cursor['cycle'], 'seconds': round(elapsed, 1), 'search_calls': search_calls, 'rank_optimizer_steps': rank_steps, **info}
                    write_json(a.out / 'progress.json', progress)
                    emit(progress)
                    trace.flush()
                    temp = a.out / 'checkpoint_pending.pt'
                    checkpoint(ppo, env, {'cursor': cursor, 'snapshots': snapshots, 'search_calls': search_calls, 'rank_steps': rank_steps, 'search_pairs': search_pairs, 'elapsed_seconds': elapsed}, temp, config)
                    temp.replace(a.out / 'checkpoint.pt')
            assert not buffer['states'] and len(cursor['full_episodes']) == a.episodes
        assert len(cursor['short_trajectories']) == a.episodes * a.short_count
        assert all((torch.equal(v, teacher.state_dict()[k]) for k, v in teacher_before.items()))
        training = {**cursor, 'seconds': prior_seconds + time.perf_counter() - start, 'optimizer_updates': ppo.updates, 'search_simulation_calls': search_calls, 'rank_optimizer_steps': rank_steps, 'ranking_pairs_total': search_pairs, 'background_construction_calls': background['background_construction_calls'], 'teacher_weights_unchanged': True, 'gate_warmup_backbone_unchanged': True, 'known_labels_accessed_in_training': False, 'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated(data.device) / 1024 ** 3 if data.device.type == 'cuda' else None}
        write_json(a.out / 'training_summary.json', training)
        evaluate(net, a.out, a.seed, anchor, a.episodes, contexts)
        fresh = Data('cpu')
        assert fresh.asset_sha256 == data.asset_sha256 and fresh.source_sha256 == data.source_sha256
        result = {'status': 'complete', 'seed': a.seed, 'training': training, 'original_assets_and_code_unchanged': True}
        write_json(a.out / 'status.json', result)
        emit({'phase': 'complete', 'seed': a.seed, 'steps': cursor['steps'], 'seconds': training['seconds']})
    except Exception as exc:
        write_json(a.out / 'status.json', {'status': 'failed', 'seed': a.seed, 'error': repr(exc)})
        raise
