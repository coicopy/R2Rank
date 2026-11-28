"""第12步：30周期训练R，冻结A/B；末10周期合并输出。"""
from .runtime import *
import argparse
from datetime import datetime
from .data import Data
from .graph_encoder import FullGraph
from .references import prepare_references
from .ranker import *
from .shared_rollout import global_same_type_search
from .export import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cycles', type=int, default=30)
    p.add_argument('--resume', type=Path)
    a = p.parse_args()
    a.out = a.out.resolve()
    assert a.cycles > 0
    a.out.mkdir(parents=True, exist_ok=bool(a.resume))
    torch.set_num_threads(4)
    seed_all(a.seed)
    data = Data('cuda:0' if torch.cuda.is_available() else 'cpu')
    graph = FullGraph(data)
    proposer, ranker, anchor, contexts, background, provenance, references = prepare_references(graph, a.seed)
    trainer = RankingTrainer(ranker)
    trainer.rng = np.random.default_rng(a.seed)
    frozen = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in [proposer, *references]]
    features_before = ranker.features.clone()
    completed = 0
    calls = 0
    pairs = 0
    rank_steps = 0
    prior_seconds = 0.0
    config = {'created_at_local': datetime.now().isoformat(), 'seed': a.seed, 'cycles': a.cycles, 'ranking_window': WINDOW, 'architecture': 'frozen A/B references + B HGT features + A continuation + type adapters/MLP; no C model', 'objective': 'same V45 ranking objective with A replacing C as continuation provider', 'universe_nodes': 3164, 'hard_prefix_locks': False, 'temperature': 1.0, 'reference_weights': [0.5, 0.5], 'global_residual_bound': GLOBAL_BOUND, 'initial_background_weight': 0.5, 'other_background_weight': 0.5, 'center': 'per context and RNA type over legal full type; not candidate block', 'search_loss': SEARCH_LOSS, 'band_KL': BAND_KL, 'prefix_margin': PREFIX_MARGIN, 'raw_l2': RAW_L2, 'learning_rate': DISCOVERY_LR, 'auxiliary_epochs_per_cycle': DISCOVERY_EPOCHS, 'search': {'roots': 22, 'shared_plans': 3, 'continuation_steps': 2, 'max_calls_per_context': 160, 'max_contexts': 5, 'supervision': 'same-type unequal mean signed deltas only; ties skipped'}, 'frozen_proposer': True, 'continuation_provider': 'A', 'C_model_required': False, 'PPO_updates': 0, 'known_labels_training': False, 'external_expression': False, 'no_ablation': True, 'historical_candidate_role': 'feature, background construction and soft reference bands; never final membership constraint', 'provenance': provenance, 'asset_sha256': data.asset_sha256, 'original_source_sha256': data.source_sha256, 'implementation_sha256': source_hashes()}
    if a.resume:
        saved = torch.load(a.resume, map_location=data.device, weights_only=True)
        old = saved['config']
        for key in ['seed', 'cycles', 'provenance', 'implementation_sha256']:
            assert old[key] == config[key], key
        ranker.load_state_dict(saved['model'])
        trainer.optimizer.load_state_dict(saved['optimizer'])
        trainer.updates = saved['optimizer_updates']
        completed = saved['completed_cycles']
        calls = saved['simulation_calls']
        pairs = saved['same_type_pairs']
        rank_steps = saved['rank_steps']
        prior_seconds = saved['seconds']
        restore_rng(saved['rng'], trainer)
        config = old
        path = a.out / 'search_supervision.jsonl'
        if path.exists():
            lines = [s for s in path.read_text().splitlines() if json.loads(s)['cycle'] <= completed]
            path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    write_json(a.out / 'config.json', config)
    write_json(a.out / 'background_contexts.json', background)
    write_json(a.out / 'graph_manifest.json', graph.manifest)
    np.save(a.out / 'historical_candidate_feature_ids.npy', anchor)
    write_json(a.out / 'status.json', {'status': 'running', 'seed': a.seed})
    start = time.perf_counter()
    if data.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(data.device)
    try:
        with (a.out / 'search_supervision.jsonl').open('a') as log:
            for cycle in range(completed + 1, a.cycles + 1):
                examples, record = global_same_type_search(proposer, ranker, a.seed, cycle)
                update = trainer.update(examples)
                calls += record['simulation_calls']
                pairs += record['pair_count']
                rank_steps += update['rank_optimizer_steps']
                log.write(json.dumps({**record, 'update': update}) + '\n')
                log.flush()
                comp = ranking_components(ranker)
                np.savez(a.out / f'ranking_components_cycle{cycle:03d}.npz', **comp)
                torch.save({'model': ranker.state_dict(), 'cycle': cycle, 'asset_sha256': data.asset_sha256}, a.out / f'model_cycle{cycle:03d}.pt')
                seconds = prior_seconds + time.perf_counter() - start
                state = {'cycle': cycle, 'completed_cycles': cycle, 'target_cycles': a.cycles, 'seed': a.seed, 'simulation_calls': calls, 'same_type_pairs': pairs, 'rank_optimizer_steps': rank_steps, 'seconds': seconds, **update}
                write_json(a.out / 'progress.json', state)
                emit({'phase': 'ranking_cycle', **state})
                temp = a.out / 'checkpoint_pending.pt'
                torch.save({'model': ranker.state_dict(), 'optimizer': trainer.optimizer.state_dict(), 'optimizer_updates': trainer.updates, 'rng': rng_state(trainer), 'completed_cycles': cycle, 'simulation_calls': calls, 'same_type_pairs': pairs, 'rank_steps': rank_steps, 'seconds': seconds, 'config': config}, temp)
                temp.replace(a.out / 'checkpoint.pt')
        assert all((all((torch.equal(v, m.state_dict()[k]) for k, v in ref.items())) for m, ref in zip([proposer, *references], frozen)))
        assert torch.equal(features_before, ranker.features)
        training = {'cycles': a.cycles, 'new_PPO_updates': 0, 'actual_control_training_actions': 0, 'simulation_calls': calls, 'same_type_comparison_pairs': pairs, 'rank_optimizer_steps': rank_steps, 'seconds': prior_seconds + time.perf_counter() - start, 'background_construction_calls': background['background_construction_calls'], 'all_frozen_models_unchanged': True, 'feature_cache_unchanged': True, 'peak_GPU_allocated_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3 if data.device.type == 'cuda' else None}
        write_json(a.out / 'training_summary.json', training)
        evaluate(ranker, a.out, a.seed, a.cycles)
        fresh = Data('cpu')
        assert fresh.asset_sha256 == data.asset_sha256 and fresh.source_sha256 == data.source_sha256
        write_json(a.out / 'status.json', {'status': 'complete', 'seed': a.seed, 'training': training})
        emit({'phase': 'complete', 'seed': a.seed, **training})
    except Exception as exc:
        write_json(a.out / 'status.json', {'status': 'failed', 'seed': a.seed, 'error': repr(exc)})
        raise
