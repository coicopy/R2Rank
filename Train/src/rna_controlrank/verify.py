"""检查独立项目：全部读盘限于项目内，重建五种子排序并核对冻结参数。"""
from .runtime import *
from .data import Data
from .graph_encoder import FullGraph
from .references import prepare_references
from .ranker import ranking_components, aggregate_rankings
from .shared_rollout import global_same_type_search
from .evaluation import load_labels


def state_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(4)
    reads=[];original_load=torch.load
    def load_inside(path,*args,**kwargs):
        resolved=Path(path).resolve()
        if not resolved.is_relative_to(ROOT):raise RuntimeError(f'项目外模型读取：{resolved}')
        reads.append(resolved.relative_to(ROOT).as_posix())
        return original_load(path,*args,**kwargs)
    torch.load=load_inside
    try:
        data=Data('cpu');graph=FullGraph(data);labels=load_labels(data);rows=[]
        for seed in range(2026,2031):
            a,ranker,anchor,contexts,background,provenance,refs=prepare_references(graph,seed)
            frozen=[state_hash(x) for x in refs]
            assert len(refs)==2 and a is refs[0]
            assert sum(p.numel() for p in ranker.parameters())==7553
            expected_bg=json.loads((ROOT/f'results/records/seed{seed}/background_contexts.json').read_text(encoding='utf-8-sig'))
            assert background==expected_bg
            components=[];error=0.
            for cycle in range(21,31):
                checkpoint=torch.load(ROOT/f'models/ranker/seed{seed}/cycle{cycle:03d}.pt',map_location='cpu',weights_only=True)
                ranker.load_state_dict(checkpoint['model'])
                c=ranking_components(ranker);components.append(c)
                old=np.load(ROOT/f'results/components/seed{seed}/cycle{cycle:03d}.npz')
                error=max(error,float(np.max(np.abs(c['score']-old['score']))))
            assert error<3e-4,(seed,error)
            scores,_,_=aggregate_rankings(components)
            order=np.lexsort((np.arange(data.nodes),-scores))
            expected=pd.read_csv(ROOT/f'results/rankings/seed{seed}.csv')
            checks=[]
            for k in [100,500,900]:
                assert set(order[:k])==set(expected.compact_id.iloc[:k]),(seed,k)
                hits=int(labels[order[:k]].sum())
                assert hits==int(expected.known_label_evaluation_only.iloc[:k].sum())
                checks.append({'top_k':k,'hits':hits,'precision':hits/k,'candidate_set_matches':True})
            # Exercise final candidate proposal and paired-rollout supervision.
            examples,search=global_same_type_search(a,ranker,seed,1)
            assert len(examples)==len(contexts)
            assert search['simulation_calls']<=800
            for record in search['contexts']:
                assert len(record['roots'])<=22 and len(set(record['roots']))==len(record['roots'])
            assert [state_hash(x) for x in refs]==frozen
            assert all(not p.requires_grad for x in refs for p in x.parameters())
            row={'seed':seed,'max_component_error':error,'checks':checks,
                 'R_parameters':7553,'backgrounds':len(contexts),
                 'search_simulations':search['simulation_calls'],'frozen_references_unchanged':True}
            rows.append(row);emit(row)
        # No original project modules are imported.
        assert not any(n in sys.modules for n in ['core','framework','v4_framework','ab_framework','hdqn_mdp'])
        result={'passed':True,'network_nodes':data.nodes,'network_edges':graph.manifest['undirected_edges'],
                'runtime_project_root':str(ROOT),'checkpoint_reads_inside_project':True,
                'no_original_algorithm_imports':True,'training_updates':0,
                'seeds':rows,'checkpoint_paths':sorted(set(reads))}
        write_json(ROOT/'checks/verification.json',result)
        emit({'passed':True,'seeds_verified':len(rows),'original_project_required':False})
        return result
    finally:torch.load=original_load
