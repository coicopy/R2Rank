"""第7步：按类型提出22候选及结构启发；B预训练使用有限前瞻。"""
from .runtime import *
from .environment import Simulator

def boundary_scores(adj, black):
    white_degree = np.asarray(adj @ (~black).astype(np.float32)).ravel()
    near2 = np.asarray(adj @ (black & (white_degree == 2)).astype(np.float32)).ravel()
    near3 = np.asarray(adj @ (black & (white_degree == 3)).astype(np.float32)).ravel()
    potential = np.asarray(adj @ ((~black) & (white_degree <= 2)).astype(np.float32)).ravel()
    return near2 + .5 * near3 + .1 * potential


def continuation_candidates(adj, black, model_order, width=8, seed=94021):
    """Fixed 3 model / 3 boundary / 2 random (for width=8), deduplicated."""
    legal = np.flatnonzero(~black)
    if len(legal) <= width:
        return legal.tolist()
    structural = boundary_scores(adj, black)
    structural_order = legal[np.lexsort((legal, -structural[legal]))]
    key = np.frombuffer(hashlib.sha256(black.tobytes()).digest()[:16], dtype='<u4')
    rng = np.random.default_rng(np.random.SeedSequence([seed, *map(int, key)]))
    model = [int(i) for i in model_order if not black[i]]
    pools = [model, structural_order.tolist(), rng.permutation(legal).tolist()]
    result = []
    for j in range(width):
        pool = pools[j % 3]
        result.append(next(int(n) for n in pool if int(n) not in result))
    return result


def lookahead(sim, adj, black, roots, model_order, width=8, beam=2, depth=3):
    baseline = int(black.sum())
    records, calls = [], 0
    for root in roots:
        first, gain, _ = sim.transition(black, int(root)); calls += 1
        second = []
        for node in continuation_candidates(adj, first, model_order, width):
            after, _, _ = sim.transition(first, node); calls += 1
            second.append((int(after.sum()) - baseline, [int(root), node], after))
        if not second:
            second = [(gain, [int(root)], first)]
        second.sort(key=lambda p: -p[0])
        best2 = second[0]
        best3 = best2
        if depth >= 3:
            for _, path, state in second[:beam]:
                for node in continuation_candidates(adj, state, model_order, width):
                    after, _, _ = sim.transition(state, node); calls += 1
                    item = (int(after.sum()) - baseline, path + [node], after)
                    if item[0] > best3[0]:
                        best3 = item
        records.append({'root': int(root), 'gain1': gain, 'gain2': best2[0],
                        'gain3': best3[0], 'path2': best2[1], 'path3': best3[1]})
    return records, calls


def stratified_roots(data,adj,black,model_order,pool,seed,width=22):
    legal=np.flatnonzero((~black)&pool);width=min(width,len(legal))
    if not width:return []
    structural=boundary_scores(adj,black);rng=np.random.default_rng(seed)
    selected=[];pools=[]
    for typ in range(3):
        ids=legal[data.true_types[legal]==typ];ids_set=set(map(int,ids))
        model=[int(i) for i in model_order if int(i) in ids_set]
        boundary=ids[np.lexsort((ids,-structural[ids]))].tolist();random=rng.permutation(ids).tolist()
        result=[]
        for k in range(min(width,len(ids))):
            source=[model,boundary,random][k%3]
            result.append(next(int(n) for n in source if int(n) not in result))
        pools.append(result)
    quotas=[7,7,8];positions=[0,0,0]
    for t in range(3):
        take=min(quotas[t],len(pools[t]),width-len(selected));selected+=pools[t][:take];positions[t]=take
    while len(selected)<width:
        for t in range(3):
            if len(selected)<width and positions[t]<len(pools[t]):
                selected.append(pools[t][positions[t]]);positions[t]+=1
    assert len(set(selected))==len(selected) and all((~black[i]) and pool[i] for i in selected)
    return selected


@torch.no_grad()
def search_examples(net,contexts,anchor,seed,cycle):
    data=net.graph.data;adj=sp.csr_matrix(data.adjacency.astype(np.float32));sim=Simulator(data)
    anchor_mask=np.isin(np.arange(data.nodes),anchor);examples=[];records=[];calls=0
    net.eval()
    for j,c in enumerate(contexts):
        black=c['black'];logits,_=net(black);score=logits[0].cpu().numpy()
        order=np.lexsort((np.arange(data.nodes),-score));pool=anchor_mask if c['name']=='initial' else ~anchor_mask
        roots=stratified_roots(data,adj,black,order,pool,seed+cycle*1000+j)
        if not roots:continue
        results,used=lookahead(sim,adj,black,roots,order,width=8,beam=2,depth=3);calls+=used
        gains=[int(r['gain3']) for r in results]
        pairs=int(np.count_nonzero(np.array(gains)[:,None]>np.array(gains)[None,:]))
        examples.append({'black':black.copy(),'roots':roots,'gains':gains,'pair_count':pairs})
        records.append({'context':c['name'],'controlled_before':int(black.sum()),'roots':roots,
            'results':results,'pair_count':pairs,'simulation_calls':used,
            'root_type_counts':dict(zip(TYPES,np.bincount(data.true_types[roots],minlength=3).tolist()))})
    assert calls<=550*len(contexts)
    return examples,{'cycle':cycle,'simulation_calls':calls,'contexts':records,
        'pair_count':sum(e['pair_count'] for e in examples)}


@torch.no_grad()
def export_components(net,contexts):
    net.eval();zero=np.zeros(net.graph.data.nodes,dtype=bool)
    details=net.details(zero);prob=details[0][0].exp().cpu().numpy()
    residual=RESIDUAL_BOUND*net.rank_from_hidden(details[5],zero)[0].tanh().cpu().numpy()
    total=np.zeros(len(zero));count=np.zeros(len(zero))
    for c in contexts:
        if c['name']=='initial':continue
        r=RESIDUAL_BOUND*net.ranking_logits(c['black'])[0].tanh().cpu().numpy()
        valid=~c['black'];total[valid]+=r[valid];count[valid]+=1
    background=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    anchor=net.anchor_mask.cpu().numpy();residual=np.where(anchor,residual,background)
    assert np.isfinite(prob).all() and abs(float(prob.sum())-1)<1e-5
    assert np.isfinite(residual).all() and np.max(np.abs(residual))<=RESIDUAL_BOUND+1e-6
    return {'probability':prob,'residual':residual,'type_probability':details[2][0].exp().cpu().numpy(),
        'raw_type_probability':details[4][0].exp().cpu().numpy(),'background_valid_count':count}


def aggregate_components(components):
    assert components
    prob=np.mean([c['probability'].astype(np.float64) for c in components],axis=0)
    residual=np.mean([c['residual'].astype(np.float64) for c in components],axis=0)
    score=np.log(prob+1e-30)+residual
    return score,prob,residual

