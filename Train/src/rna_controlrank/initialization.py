"""阶段初始化：共享控制预训练→类型预训练→A/B分别训练。"""
from .runtime import *
from .policy import *

def initialize_type_policy(net,path):
    saved=torch.load(path,map_location=net.graph.device,weights_only=True)
    assert saved['asset_sha256']==net.graph.data.asset_sha256
    assert saved['training_config']['original_source_sha256']==net.graph.data.source_sha256
    assert len(saved['progress']['completed_episodes'])==10
    missing,unexpected=net.load_state_dict(saved['model'],strict=False)
    assert not unexpected
    expected=[k for k in net.state_dict() if k.startswith(('type_head.','within_actor.'))]
    assert set(missing)==set(expected),(missing,expected)
    # Unchanged V4 actor defines the frozen candidate set without reading labels.
    reference=HGTControlPolicy(net.graph).to(net.graph.device)
    reference.load_state_dict(saved['model']);reference.eval();net.eval()
    with torch.no_grad():
        state=np.zeros(net.graph.data.nodes,dtype=bool)
        old,_=reference(state);new,_=net(state)
        old_prob=torch.softmax(old,1)[0].cpu().numpy()
        new_prob=torch.softmax(new,1)[0].cpu().numpy()
    error=float(np.max(np.abs(old_prob-new_prob)))
    assert error<1e-6,error
    old_order=np.lexsort((np.arange(len(old_prob)),-old_prob))
    return old_order[:500].copy(),{'initial_probability_max_error':error,
        'V4_seed':saved['training_config']['seed'],'V4_completed_episodes':10,
        'V4_checkpoint_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def initialize_reference_a(net,seed):
    folder=model_dir(seed,'type_warmup')
    path=folder/'checkpoint.pt';saved=torch.load(path,map_location=net.graph.device,weights_only=True)
    assert saved['asset_sha256']==net.graph.data.asset_sha256
    assert saved['training_config']['original_source_sha256']==net.graph.data.source_sha256
    assert saved['training_config']['seed']==seed and len(saved['progress']['completed_episodes'])==30
    net.load_state_dict(saved['model'])
    # Start with equal mass only among available types; not a final quota.
    nn.init.zeros_(net.type_head[-1].weight);nn.init.zeros_(net.type_head[-1].bias)
    teacher=TypeWarmupPolicy(net.graph).to(net.graph.device);teacher.load_state_dict(saved['model'])
    teacher.eval();teacher.requires_grad_(False)
    anchor_path=folder/'historical_candidates.npy';anchor=np.load(anchor_path)
    assert len(np.unique(anchor))==500
    provenance={'V41_seed':seed,'V41_checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'anchor_sha256':hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
        'prior_complete_episodes':40,'reference':'same-seed frozen V4.1; conditional distributions only',
        'anchor':'same-seed ORIGINAL V4 top500, inherited without reading label columns'}
    return teacher,anchor,provenance


def initialize_reference_b(net,seed):
    folder=model_dir(seed,'type_warmup')
    path=folder/'checkpoint.pt';saved=torch.load(path,map_location=net.graph.device,weights_only=True)
    assert saved['asset_sha256']==net.graph.data.asset_sha256
    assert saved['training_config']['original_source_sha256']==net.graph.data.source_sha256
    assert saved['training_config']['seed']==seed and len(saved['progress']['completed_episodes'])==30
    missing,unexpected=net.load_state_dict(saved['model'],strict=False)
    assert not unexpected and missing and all(k.startswith('ranking_head.') for k in missing)
    nn.init.zeros_(net.type_head[-1].weight);nn.init.zeros_(net.type_head[-1].bias)
    teacher=TypeWarmupPolicy(net.graph).to(net.graph.device);teacher.load_state_dict(saved['model'])
    teacher.eval();teacher.requires_grad_(False)
    anchor_path=folder/'historical_candidates.npy';anchor=np.load(anchor_path)
    net.set_anchor(anchor)
    provenance={'V41_seed':seed,'V41_checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'anchor_sha256':hashlib.sha256(anchor_path.read_bytes()).hexdigest(),'prior_complete_episodes':40,
        'reference':'same-seed V41 conditional only; original V4 candidate500',
        'no_biomarker_label_read':True}
    return teacher,anchor,provenance

