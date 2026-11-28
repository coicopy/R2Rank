"""训练参考A：30完整回合＋240短轨迹。"""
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
    args = p.parse_args()
    assert args.episodes > 0 and args.short_count > 0 and (args.short_length > 1) and (args.rollout > 1)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_all(args.seed)
    data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = FullGraph(data)
    net = ReferenceAPolicy(graph).to(data.device)
    teacher, anchor, provenance = initialize_reference_a(net, args.seed)
    teacher_fingerprint = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    warmup_frozen = {k: v.detach().clone() for k, v in net.state_dict().items() if not k.startswith(('type_head.', 'critic.'))}
    ppo = ReferenceAPPO(net, teacher, batch_size=args.batch_size, epochs=args.ppo_epochs, seed=args.seed)
    env = Simulator(data)
    cursor = new_cursor()
    snapshots = []
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'created_at_local': datetime.now().isoformat(), 'architecture': 'full HGT + independent type gate + inherited conditional actors + critic; retention PPO', 'provenance': provenance, 'prior_complete_episodes': 40, 'gamma': 0.99, 'gae_lambda': 0.95, 'clip': 0.2, 'learning_rates': {'gate_warmup': 0.0003, 'joint': 0.0001}, 'type_entropy_coefficient': 0.05, 'within_entropy_coefficient': 0.01, 'conditional_reference_KL_coefficient': 0.05, 'entropy': 'normalize type by log active types; within by log legal type size; equal active-type mean', 'retention': 'equal active-type mean KL(frozen V41 conditional || new conditional); never teacher gate', 'reward': 'actual newly controlled /10; unchanged', 'value_coefficient': 0.5, 'gradient_clip': 0.5, 'target_kl': 0.03, 'gate_initialization': 'zero final gate layer, equal active type mass only at initialization; no actor baseline', 'short_trajectory_GAE': 'buffer ends at every reset; true terminal bootstrap0, truncation bootstrap V(next)', 'stages': 'first5 full episodes AND their short starts gate+critic only; subsequent cycles joint', 'training_stop': 'all30 full plus all240 shorts then final update; final checkpoint, no label-based selection', 'known_labels_training': False, 'external_expression': False, 'no_ablation': True, 'search_during_training_or_ranking': False, 'asset_sha256': data.asset_sha256, 'original_source_sha256': data.source_sha256, 'implementation_sha256': source_hashes()})
    if args.resume:
        saved = torch.load(args.resume, map_location=data.device, weights_only=True)
        old = saved['training_config']
        for key in ['seed', 'episodes', 'short_count', 'short_length', 'warmup_episodes', 'rollout', 'batch_size', 'ppo_epochs', 'provenance', 'implementation_sha256']:
            assert old[key] == config[key], key
        net.load_state_dict(saved['model'])
        ppo.optimizer.load_state_dict(saved['optimizer'])
        ppo.updates = saved['optimizer_updates']
        cursor = saved['progress']['cursor']
        snapshots = saved['progress']['snapshots']
        env.black = saved['environment_black'].cpu().numpy().copy()
        restore_rng(saved['rng'], ppo)
        assert cursor['phase'] != 'finished'
        config['starting_step'] = cursor['steps']
    write_json(args.out / 'config.json', config)
    write_json(args.out / 'graph_manifest.json', graph.manifest)
    np.save(args.out / 'historical_candidates.npy', anchor)
    write_json(args.out / 'status.json', {'status': 'running', 'seed': args.seed})
    start = time.perf_counter()
    buffer = blank_rollout()
    initial, _ = initial_probabilities(net)
    np.save(args.out / 'initial_policy_before_training.npy', initial)
    if data.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(data.device)
    try:
        with (args.out / 'training_trace.jsonl').open('w') as trace, (args.out / 'ppo_updates.jsonl').open('w') as updates:
            while cursor['phase'] != 'finished':
                stage = 'gate_warmup' if cursor['cycle'] <= args.warmup_episodes else 'joint'
                if ppo.stage != stage:
                    ppo.set_stage(stage)
                net.eval()
                black = env.black.copy()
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
                cut = done or (cursor['phase'] == 'short' and cursor['trajectory_actions'] == args.short_length)
                event = {'step': cursor['steps'], 'kind': cursor['phase'], 'cycle': cursor['cycle'], 'short_index': cursor['short_index'], 'trajectory_id': cursor['trajectory_id'], 'trajectory_step': cursor['trajectory_actions'], 'node': node, 'group': group, 'local': local, 'reward': reward, 'controlled': int(env.black.sum()), 'done': done, 'reset_boundary': cut, 'truncated': bool(cut and (not done)), 'old_log_prob': lp, 'old_scaled_value': value, 'stage': stage}
                trace.write(json.dumps(event) + '\n')
                if len(buffer['states']) >= args.rollout or cut:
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
                        record, cycle_finished = advance_trajectory(cursor, env, done, args.short_count, args.episodes)
                        if kind == 'full':
                            emit({'phase': 'full_episode_complete', 'seed': args.seed, **record})
                    if stage == 'gate_warmup':
                        assert all((torch.equal(v, net.state_dict()[k]) for k, v in warmup_frozen.items()))
                    if cycle_finished:
                        net.eval()
                        with torch.no_grad():
                            logits, _, tlp, _ = net.distribution_parts(np.zeros(data.nodes, dtype=bool))
                        prob = logits[0].exp().cpu().numpy()
                        snapshots.append({'completed_cycles': len(cursor['full_episodes']), 'step': cursor['steps'], 'type_probabilities': dict(zip(TYPES, tlp[0].exp().cpu().tolist())), 'policy_entropy': float(-(prob * np.log(np.maximum(prob, 1e-30))).sum()), 'overlap_with_frozen_V4_top500': len(set(np.lexsort((np.arange(data.nodes), -prob))[:500]) & set(anchor))})
                        np.save(args.out / f"initial_policy_cycle{len(cursor['full_episodes']):03d}.npy", prob)
                        write_json(args.out / 'unlabelled_ranking_diagnostics.json', snapshots)
                    progress = {'phase': cursor['phase'], 'seed': args.seed, 'step': cursor['steps'], 'completed_episodes': len(cursor['full_episodes']), 'target_episodes': args.episodes, 'completed_shorts': len(cursor['short_trajectories']), 'target_shorts': args.episodes * args.short_count, 'initial_state_visits': cursor['initial_state_visits'], 'cycle': cursor['cycle'], 'seconds': round(time.perf_counter() - start, 1), **info}
                    write_json(args.out / 'progress.json', progress)
                    emit(progress)
                    trace.flush()
                    temp = args.out / 'checkpoint_pending.pt'
                    checkpoint(ppo, env, {'cursor': cursor, 'snapshots': snapshots}, temp, config)
                    temp.replace(args.out / 'checkpoint.pt')
            assert not buffer['states'] and len(cursor['full_episodes']) == args.episodes
        assert len(cursor['short_trajectories']) == args.episodes * args.short_count
        assert all((torch.equal(v, teacher.state_dict()[k]) for k, v in teacher_fingerprint.items()))
        training = {**cursor, 'seconds': time.perf_counter() - start, 'optimizer_updates': ppo.updates, 'teacher_weights_unchanged': True, 'gate_warmup_backbone_unchanged': True, 'known_labels_accessed_in_training': False, 'search_simulation_calls_in_training': 0, 'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated(data.device) / 1024 ** 3 if data.device.type == 'cuda' else None}
        write_json(args.out / 'training_summary.json', training)
        evaluate(net, args.out, args.seed, anchor)
        fresh = Data('cpu')
        assert fresh.asset_sha256 == data.asset_sha256 and fresh.source_sha256 == data.source_sha256
        result = {'status': 'complete', 'seed': args.seed, 'training': training, 'original_assets_and_code_unchanged': True, 'total_seconds': time.perf_counter() - start}
        write_json(args.out / 'status.json', result)
        emit(result)
    except Exception as exc:
        write_json(args.out / 'status.json', {'status': 'failed', 'seed': args.seed, 'error': repr(exc)})
        raise
