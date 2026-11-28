"""训练共享HGT/PPO基础策略，10个完整回合。"""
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
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--rollout', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--ppo-epochs', type=int, default=4)
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    if args.episodes < 1 or args.rollout < 2 or args.batch_size < 1:
        p.error('Invalid training budget')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_all(args.seed)
    data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = FullGraph(data)
    net = HGTControlPolicy(graph).to(data.device)
    ppo = PPO(net, batch_size=args.batch_size, epochs=args.ppo_epochs, seed=args.seed)
    env = Simulator(data)
    steps = 0
    episode_steps = 0
    episodes = []
    rollouts = 0
    initial_visits = 0
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'created_at_local': datetime.now().isoformat(), 'architecture': 'two-layer full-graph HGT32 heads2 + shared global RNA actor + type-pooled critic', 'device': str(data.device), 'gamma': 0.99, 'gae_lambda': 0.95, 'learning_rate': 0.0003, 'clip': 0.2, 'entropy_coefficient': 0.01, 'value_coefficient': 0.5, 'gradient_clip': 0.5, 'target_kl': 0.03, 'reward': 'actual newly controlled RNA /10; constant rescaling only', 'raw_reward_logged': True, 'action_space': 'one action per unique legal RNA; no subgraph selection actor', 'PPO_training_behavior': 'only own current policy, no search or teacher demonstrations', 'training_stop': 'exact number of completed episodes, final PPO update included', 'rank_export': 'all-white actor probabilities, compact_id tie break, final checkpoint only', 'auxiliary_ensemble': 'equal arithmetic mean probability over all3 seeds; primary remains per-seed mean', 'search_control': 'frozen depth3,22 roots,8 continuation,beam2 every4 decisions; not PPO training', 'primary_k': 500, 'report_k': [100, 200, 500, 900], 'no_ablation': True, 'benchmark_scope': 'released name-aligned lists; RDDriver not retrained; historical HATZFS local12k budget differs', 'external_expression': False, 'known_labels_training': False, 'asset_sha256': data.asset_sha256, 'original_source_sha256': data.source_sha256, 'implementation_sha256': source_hashes()})
    if args.resume:
        saved = torch.load(args.resume, map_location=data.device, weights_only=True)
        assert saved['asset_sha256'] == data.asset_sha256 and saved['training_config']['seed'] == args.seed
        previous = saved['training_config']
        for key in ['gamma', 'gae_lambda', 'learning_rate', 'clip', 'entropy_coefficient', 'value_coefficient', 'rollout', 'batch_size', 'ppo_epochs', 'implementation_sha256']:
            assert previous[key] == config[key], key
        net.load_state_dict(saved['model'])
        ppo.optimizer.load_state_dict(saved['optimizer'])
        ppo.updates = saved['optimizer_updates']
        env.black = saved['environment_black'].cpu().numpy().copy()
        state = saved['progress']
        steps = state['steps']
        episode_steps = state['current_episode_actions']
        episodes = state['completed_episodes']
        rollouts = state['rollouts']
        initial_visits = state['initial_state_visits']
        assert len(episodes) < args.episodes
        config['resume_checkpoint_sha256'] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
        config['starting_total_steps'] = steps
        config['starting_completed_episodes'] = len(episodes)
        restore_rng(saved['rng'], ppo)
    write_json(args.out / 'config.json', config)
    write_json(args.out / 'graph_manifest.json', graph.manifest)
    write_json(args.out / 'status.json', {'status': 'running'})
    if data.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(data.device)
    start = time.perf_counter()
    buffer = blank_rollout()
    last_reported_episodes = len(episodes)
    initial, _ = initial_probabilities(net)
    np.save(args.out / 'initial_policy_before_training.npy', initial)
    snapshots = []
    previous_initial = initial
    training_metrics = []
    try:
        with (args.out / 'training_trace.jsonl').open('w') as trace, (args.out / 'ppo_updates.jsonl').open('w') as updates:
            while len(episodes) < args.episodes:
                net.eval()
                black = env.black.copy()
                if not black.any():
                    initial_visits += 1
                node, lp, value = net.act(black, sample=True)
                group, local = data.memberships[node][0]
                reward, _, done = env.step(group, local)
                for key, item in zip(buffer, [black, node, lp, value, reward / 10.0, done]):
                    buffer[key].append(item)
                steps += 1
                episode_steps += 1
                event = {'step': steps, 'episode': len(episodes) + 1, 'node': node, 'group': group, 'local': local, 'reward': reward, 'controlled': int(env.black.sum()), 'done': done, 'old_log_prob': lp, 'old_scaled_value': value}
                trace.write(json.dumps(event) + '\n')
                if done:
                    episodes.append({'episode': len(episodes) + 1, 'active_nodes': episode_steps, 'end_step': steps})
                    emit({'phase': 'episode_complete', 'seed': args.seed, **episodes[-1]})
                    episode_steps = 0
                    if len(episodes) < args.episodes:
                        env.reset()
                if len(buffer['states']) >= args.rollout or len(episodes) == args.episodes:
                    next_value = 0.0 if buffer['dones'][-1] else net.act(env.black, sample=False)[2]
                    info = ppo.update(buffer, next_value)
                    rollouts += 1
                    update = {'rollout': rollouts, 'step': steps, **info}
                    updates.write(json.dumps(update) + '\n')
                    updates.flush()
                    training_metrics.append(update)
                    buffer = blank_rollout()
                    progress = {'phase': 'PPO_training', 'seed': args.seed, 'step': steps, 'completed_episodes': len(episodes), 'target_episodes': args.episodes, 'current_episode_actions': episode_steps, 'current_controlled': int(env.black.sum()), 'rollouts': rollouts, 'initial_state_visits': initial_visits, 'seconds': round(time.perf_counter() - start, 1), **info}
                    if len(episodes) > last_reported_episodes:
                        prob, v = initial_probabilities(net)
                        snapshot = {'completed_episodes': len(episodes), 'step': steps, 'initial_scaled_value': v, 'entropy': float(-(prob * np.log(np.maximum(prob, 1e-30))).sum()), 'max_probability': float(prob.max()), 'KL_from_previous': float((prob * (np.log(np.maximum(prob, 1e-30)) - np.log(np.maximum(previous_initial, 1e-30)))).sum())}
                        snapshots.append(snapshot)
                        previous_initial = prob
                        last_reported_episodes = len(episodes)
                        np.save(args.out / f'initial_policy_episode{len(episodes):03d}.npy', prob)
                        write_json(args.out / 'unlabelled_ranking_diagnostics.json', snapshots)
                    write_json(args.out / 'progress.json', progress)
                    emit(progress)
                    trace.flush()
                    checkpoint(ppo, env, {'steps': steps, 'current_episode_actions': episode_steps, 'completed_episodes': episodes, 'rollouts': rollouts, 'initial_state_visits': initial_visits}, args.out / 'checkpoint.pt', config)
            assert not buffer['states'] and len(episodes) == args.episodes
        training = {'steps': steps, 'completed_episodes': episodes, 'rollouts': rollouts, 'optimizer_updates': ppo.updates, 'initial_state_visits': initial_visits, 'seconds': time.perf_counter() - start, 'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated(data.device) / 1024 ** 3 if data.device.type == 'cuda' else None, 'search_simulation_calls_in_training': 0, 'known_labels_accessed_in_training': False}
        write_json(args.out / 'training_summary.json', training)
        fresh = Data('cpu')
        assert fresh.asset_sha256 == data.asset_sha256 and fresh.source_sha256 == data.source_sha256
        result = {'status': 'complete', 'seed': args.seed, 'training': training, 'network_assets_unchanged': True, 'total_seconds': time.perf_counter() - start}
        write_json(args.out / 'status.json', result)
        emit({'phase': 'complete', **result})
    except Exception as exc:
        write_json(args.out / 'status.json', {'status': 'failed', 'error': repr(exc)})
        raise
