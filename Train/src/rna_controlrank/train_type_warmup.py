"""训练类型分配预热策略，30个完整回合。"""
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
    p.add_argument('--rollout', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--ppo-epochs', type=int, default=4)
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    assert args.episodes > 0 and args.rollout > 1
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_all(args.seed)
    data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = FullGraph(data)
    net = TypeWarmupPolicy(graph).to(data.device)
    source = model_dir(args.seed,'shared_base') / 'checkpoint.pt'
    anchor, warm = initialize_type_policy(net, source)
    assert warm['V4_seed'] == args.seed
    ppo = PPO(net, epochs=args.ppo_epochs, batch_size=args.batch_size, seed=args.seed)
    env = Simulator(data)
    steps = 0
    episode_steps = 0
    episodes = []
    rollouts = 0
    visits = 0
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'created_at_local': datetime.now().isoformat(), 'architecture': 'V4 full HGT + explicit residual type mass + per-type residual within score + inherited critic; PPO', 'warm_start': warm, 'new_complete_episodes': args.episodes, 'prior_V4_complete_episodes': 10, 'optimizer': 'new Adam; V4 optimizer not transferred across changed architecture', 'gamma': 0.99, 'gae_lambda': 0.95, 'learning_rate': 0.0003, 'clip': 0.2, 'entropy_coefficient': 0.01, 'value_coefficient': 0.5, 'target_kl': 0.03, 'reward': 'newly controlled /10, unchanged', 'sampling': 'joint categorical(type probability times conditional node probability), on-policy only', 'type_mass': 'logsumexp inherited shared actor legal logits + learned type residual', 'within_type_score': 'inherited shared actor + learned per-type residual', 'reference_regularizer': False, 'no_label_based_type_prior_or_quota': True, 'external_expression': False, 'known_labels_training': False, 'no_ablation': True, 'search_during_training_or_ranking': False, 'rankings': 'all-white final raw joint probability; same-seed frozen V4 top500 constrained rerank', 'training_stop': 'fixed new complete episodes; final PPO update included, no best checkpoint selection', 'asset_sha256': data.asset_sha256, 'original_source_sha256': data.source_sha256, 'implementation_sha256': source_hashes()})
    if args.resume:
        saved = torch.load(args.resume, map_location=data.device, weights_only=True)
        old = saved['training_config']
        for key in ['seed', 'rollout', 'batch_size', 'ppo_epochs', 'warm_start', 'implementation_sha256']:
            assert old[key] == config[key], key
        assert saved['asset_sha256'] == data.asset_sha256
        net.load_state_dict(saved['model'])
        ppo.optimizer.load_state_dict(saved['optimizer'])
        ppo.updates = saved['optimizer_updates']
        env.black = saved['environment_black'].cpu().numpy().copy()
        progress = saved['progress']
        steps = progress['steps']
        episode_steps = progress['current_episode_actions']
        episodes = progress['completed_episodes']
        rollouts = progress['rollouts']
        visits = progress['initial_state_visits']
        assert len(episodes) < args.episodes
        restore_rng(saved['rng'], ppo)
        config['starting_total_steps'] = steps
        config['starting_completed_episodes'] = len(episodes)
    np.save(args.out / 'historical_candidates.npy', anchor)
    write_json(args.out / 'config.json', config)
    write_json(args.out / 'graph_manifest.json', graph.manifest)
    write_json(args.out / 'status.json', {'status': 'running', 'seed': args.seed})
    start = time.perf_counter()
    buffer = blank_rollout()
    snapshots = []
    last_episode = len(episodes)
    if data.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(data.device)
    initial, _ = initial_probabilities(net)
    np.save(args.out / 'initial_policy_before_training.npy', initial)
    try:
        with (args.out / 'training_trace.jsonl').open('w') as trace, (args.out / 'ppo_updates.jsonl').open('w') as updates:
            while len(episodes) < args.episodes:
                net.eval()
                black = env.black.copy()
                if not black.any():
                    visits += 1
                node, lp, value = net.act(black, sample=True)
                group, local = data.memberships[node][0]
                reward, _, done = env.step(group, local)
                for key, item in zip(buffer, [black, node, lp, value, reward / 10.0, done]):
                    buffer[key].append(item)
                steps += 1
                episode_steps += 1
                trace.write(json.dumps({'step': steps, 'episode': len(episodes) + 1, 'node': node, 'group': group, 'local': local, 'reward': reward, 'controlled': int(env.black.sum()), 'done': done, 'old_log_prob': lp, 'old_scaled_value': value}) + '\n')
                if done:
                    episodes.append({'episode': len(episodes) + 1, 'active_nodes': episode_steps, 'end_step': steps})
                    episode_steps = 0
                    emit({'phase': 'episode_complete', 'seed': args.seed, **episodes[-1]})
                    if len(episodes) < args.episodes:
                        env.reset()
                if len(buffer['states']) >= args.rollout or len(episodes) == args.episodes:
                    next_value = 0.0 if buffer['dones'][-1] else net.act(env.black, sample=False)[2]
                    info = ppo.update(buffer, next_value)
                    rollouts += 1
                    updates.write(json.dumps({'rollout': rollouts, 'step': steps, **info}) + '\n')
                    updates.flush()
                    buffer = blank_rollout()
                    progress = {'phase': 'PPO_training', 'seed': args.seed, 'step': steps, 'completed_episodes': len(episodes), 'target_episodes': args.episodes, 'current_episode_actions': episode_steps, 'current_controlled': int(env.black.sum()), 'rollouts': rollouts, 'initial_state_visits': visits, 'seconds': round(time.perf_counter() - start, 1), **info}
                    if len(episodes) > last_episode:
                        net.eval()
                        with torch.no_grad():
                            logits, _, type_lp, _ = net.distribution_parts(np.zeros(data.nodes, dtype=bool))
                        prob = logits[0].exp().cpu().numpy()
                        snapshot = {'completed_episodes': len(episodes), 'step': steps, 'entropy': float(-(prob * np.log(np.maximum(prob, 1e-30))).sum()), 'type_probabilities': dict(zip(TYPES, type_lp[0].exp().cpu().tolist())), 'top500_overlap_with_frozen_V4': len(set(np.lexsort((np.arange(data.nodes), -prob))[:500]) & set(anchor))}
                        snapshots.append(snapshot)
                        np.save(args.out / f'initial_policy_episode{len(episodes):03d}.npy', prob)
                        write_json(args.out / 'unlabelled_ranking_diagnostics.json', snapshots)
                        last_episode = len(episodes)
                    write_json(args.out / 'progress.json', progress)
                    emit(progress)
                    trace.flush()
                    checkpoint(ppo, env, {'steps': steps, 'current_episode_actions': episode_steps, 'completed_episodes': episodes, 'rollouts': rollouts, 'initial_state_visits': visits}, args.out / 'checkpoint.pt', config)
        training = {'steps': steps, 'completed_episodes': episodes, 'initial_state_visits': visits, 'rollouts': rollouts, 'optimizer_updates': ppo.updates, 'seconds': time.perf_counter() - start, 'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated(data.device) / 1024 ** 3 if data.device.type == 'cuda' else None, 'known_labels_accessed_in_training': False, 'search_simulation_calls_in_training': 0}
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
