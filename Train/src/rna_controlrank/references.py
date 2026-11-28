"""第9步：冻结A/B、建立双参考基础分并准备B的节点特征。"""
from .runtime import *
from .policy import *
from .backgrounds import make_contexts
from .ranker import RNARanker

@torch.no_grad()
def prepare_references(graph,seed):
    """Load A and B; recover contexts/features; load a paired random R start."""
    data=graph.data
    afolder=model_dir(seed,'reference_A')
    bfolder=model_dir(seed,'reference_B')
    apath=afolder/'checkpoint.pt';bpath=bfolder/'checkpoint.pt'
    saved_a=torch.load(apath,map_location=data.device,weights_only=True)
    saved_b=torch.load(bpath,map_location=data.device,weights_only=True)
    for saved in [saved_a,saved_b]:
        assert saved['asset_sha256']==data.asset_sha256
        assert saved['training_config']['original_source_sha256']==data.source_sha256
        assert saved['training_config']['seed']==seed
        assert saved['progress']['cursor']['phase']=='finished'
    anchor_path=bfolder/'historical_candidates.npy'
    anchor=np.load(anchor_path)
    reference_b=ReferenceBPolicy(graph).to(data.device)
    reference_b.load_state_dict(saved_b['model']);reference_b.set_anchor(anchor)
    reference_a=ReferenceAPolicy(graph).to(data.device)
    reference_a.load_state_dict(saved_a['model'])
    for model in [reference_a,reference_b]:model.eval();model.requires_grad_(False)
    contexts,background=make_contexts(data,anchor,seed)
    features=[];initial=None;logs_initial=None
    for index,c in enumerate(contexts):
        details_b=reference_b.details(c['black'])
        qb=details_b[3];qa=reference_a.distribution_parts(c['black'])[3]
        feat=torch.zeros((data.nodes,36),device=data.device)
        q=np.zeros(data.nodes);logs=[np.zeros(data.nodes),np.zeros(data.nodes)]
        for t,ids in graph.ids.items():
            legal=~torch.as_tensor(c['black'],device=data.device)[ids]
            mean=(qb[t][0].exp()+qa[t][0].exp())/2
            safe=mean.clamp_min(1e-30).log()
            normalized=(safe-safe[legal].mean())/10 if bool(legal.any()) else torch.zeros_like(safe)
            disagreement=(qb[t][0].masked_fill(~legal,0)-qa[t][0].masked_fill(~legal,0)).abs().clamp_max(20)/10
            feat[ids]=torch.cat([details_b[5][t].reshape(len(ids),32),reference_b.anchor_mask[ids,None].float(),
                torch.full((len(ids),1),float(c['black'].mean()),device=data.device),
                normalized[:,None].clamp(-3,3),disagreement[:,None]],1)
            q[ids.cpu().numpy()]=mean.cpu().numpy()
            logs[0][ids.cpu().numpy()]=qa[t][0].cpu().numpy()
            logs[1][ids.cpu().numpy()]=qb[t][0].cpu().numpy()
        features.append(feat.detach())
        if index==0:initial=q;logs_initial=logs
    probability=np.zeros(data.nodes)
    for j in range(3):
        mask=data.true_types==j
        probability[mask]=initial[mask]/initial[mask].sum()/3
    assert np.isfinite(probability).all() and (probability>0).all() and abs(probability.sum()-1)<1e-10
    ranker=RNARanker(graph,anchor,contexts,torch.stack(features),probability,logs_initial).to(data.device)
    init_path=ROOT/'models/ranker_initial'/f'seed{seed}.pt'
    initial_r=torch.load(init_path,map_location='cpu',weights_only=True)
    assert initial_r['seed']==seed
    ranker.load_state_dict(initial_r['model'])
    torch.set_rng_state(initial_r['torch_rng'].cpu())
    if data.device.type=='cuda' and initial_r['cuda_rng']:
        torch.cuda.set_rng_state_all([x.cpu() for x in initial_r['cuda_rng']])
    provenance={'seed':seed,'reference_A_sha256':hashlib.sha256(apath.read_bytes()).hexdigest(),
        'reference_B_sha256':hashlib.sha256(bpath.read_bytes()).hexdigest(),
        'historical_candidate_sha256':hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
        'R_initialization_sha256':hashlib.sha256(init_path.read_bytes()).hexdigest(),
        'continuation_provider':'A','C_model_required':False,'reference_weights':[.5,.5],
        'reference_temperature':1.,'no_prefix_membership_lock':True,'new_PPO_updates':0,
        'new_expression':False,'biomarker_labels_used':False}
    return reference_a,ranker,anchor,contexts,background,provenance,[reference_a,reference_b]

