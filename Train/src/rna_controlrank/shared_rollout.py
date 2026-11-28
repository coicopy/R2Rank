"""第10步：同背景、三组共同两步续程，生成同类型排序监督。"""
from .runtime import *
from .environment import Simulator
from .candidates import boundary_scores,stratified_roots

def apply_sequence(sim,black,sequence):
    state=black.copy();actual=[];gains=[]
    for node in sequence:
        if state[node]:continue
        state,gain,_=sim.transition(state,int(node));actual.append(int(node));gains.append(int(gain))
    return state,actual,gains


def common_continuations(data,adj,black,roots,model_order,seed):
    excluded=np.zeros(data.nodes,dtype=bool);excluded[roots]=True
    legal=np.flatnonzero((~black)&(~excluded))
    if not len(legal):return [[],[],[]]
    key=np.frombuffer(hashlib.sha256(black.tobytes()).digest()[:16],dtype='<u4')
    rng=np.random.default_rng(np.random.SeedSequence([seed,*map(int,key)]))
    allowed=set(map(int,legal));model=[int(i) for i in model_order if int(i) in allowed]
    structural=boundary_scores(adj,black);boundary=legal[np.lexsort((legal,-structural[legal]))].tolist()
    return [model[:2],boundary[:2],rng.permutation(legal)[:2].tolist()]


@torch.no_grad()
def matched_search(proposer,discovery,seed,cycle):
    data=proposer.graph.data;adj=sp.csr_matrix(data.adjacency.astype(np.float32));sim=Simulator(data)
    examples=[];records=[];total_calls=0;discovery.eval();raw=discovery.raw()
    for j,c in enumerate(discovery.contexts):
        black=c['black'];dscore=discovery.context_scores(j,raw).cpu().numpy();order=np.lexsort((np.arange(data.nodes),-dscore))
        pool=discovery.pools[j].cpu().numpy()
        roots=stratified_roots(data,adj,black,order,pool,seed+cycle*1000+j)
        if not roots:continue
        lp,_=proposer(black);control_order=np.lexsort((np.arange(data.nodes),-lp[0].cpu().numpy()))
        plans=common_continuations(data,adj,black,roots,control_order,seed+44000+cycle*10+j)
        baselines=[];calls=0
        for plan in plans:
            after,actual,gains=apply_sequence(sim,black,plan);calls+=len(actual)
            baselines.append({'planned':plan,'actual':actual,'step_gains':gains,'controlled':int(after.sum())})
        root_records=[];means=[];stds=[]
        for node in roots:
            first,gain,_=sim.transition(black,node);calls+=1;cases=[];delta=[]
            for plan,baseline in zip(plans,baselines):
                after,actual,gains=apply_sequence(sim,first,plan);calls+=len(actual)
                value=int(after.sum())-baseline['controlled'];delta.append(value)
                cases.append({'continuation_actual':actual,'continuation_gains':gains,'controlled':int(after.sum()),'delta':value})
            mean=float(np.mean(delta));std=float(np.std(delta));means.append(mean);stds.append(std)
            root_records.append({'root':int(node),'gain1':int(gain),'cases':cases,'mean_delta':mean,'std_delta':std})
        means=np.asarray(means);stds=np.asarray(stds);pairs=int((means[:,None]>means[None,:]+1e-8).sum())
        assert calls<=160
        examples.append({'context_index':j,'roots':roots,'means':means,'stds':stds,'pair_count':pairs})
        records.append({'context':c['name'],'context_index':j,'controlled_before':int(black.sum()),'roots':roots,
            'baselines':baselines,'results':root_records,'pair_count':pairs,'simulation_calls':calls,
            'root_type_counts':dict(zip(TYPES,np.bincount(data.true_types[roots],minlength=3).tolist()))})
        total_calls+=calls
    return examples,{'cycle':cycle,'simulation_calls':total_calls,'contexts':records,'pair_count':sum(e['pair_count'] for e in examples)}


@torch.no_grad()
def global_same_type_search(proposer,ranker,seed,cycle):
    examples,record=matched_search(proposer,ranker,seed,cycle)
    for example,context in zip(examples,record['contexts']):
        types=proposer.graph.data.true_types[example['roots']];means=example['means']
        positive=(means[:,None]>means[None,:]+1e-8)&(types[:,None]==types[None,:])
        count=int(positive.sum());example['types']=types;example['pair_count']=count
        context['all_type_pair_count']=context['pair_count'];context['pair_count']=count
        context['same_type_pairs']={t:int((positive&(types[:,None]==j)).sum()) for j,t in enumerate(TYPES)}
    record['pair_count']=sum(e['pair_count'] for e in examples)
    return examples,record

