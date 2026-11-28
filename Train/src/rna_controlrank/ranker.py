"""第8步：类型适配器、共享MLP、有界修正与R排序损失。"""
from .runtime import *

class RNARanker(nn.Module):
    def __init__(self,graph,anchor,contexts,features,reference_probability,reference_logs):
        super().__init__();self.graph=graph;self.contexts=contexts
        self.adapter=nn.ModuleDict({t:nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.Linear(32,32)) for t in TYPES})
        self.scorer=nn.Sequential(nn.Linear(36,32),nn.Tanh(),nn.Linear(32,1))
        for adapter in self.adapter.values():nn.init.zeros_(adapter[-1].weight);nn.init.zeros_(adapter[-1].bias)
        nn.init.zeros_(self.scorer[-1].weight);nn.init.zeros_(self.scorer[-1].bias)
        self.register_buffer('features',features,persistent=False)
        self.register_buffer('base',torch.as_tensor(np.log(reference_probability),dtype=torch.float32,device=graph.device),persistent=False)
        self.register_buffer('reference_probability',torch.as_tensor(reference_probability,dtype=torch.float64,device=graph.device),persistent=False)
        mask=torch.zeros(graph.data.nodes,dtype=torch.bool,device=graph.device);mask[torch.as_tensor(anchor,device=graph.device)]=True
        self.register_buffer('anchor_mask',mask,persistent=False)
        valid=torch.stack([torch.as_tensor(~c['black'],device=graph.device) for c in contexts])
        self.register_buffer('valid',valid,persistent=False)
        pools=torch.stack([mask if c['name']=='initial' else ~mask for c in contexts])&valid
        self.register_buffer('pools',pools,persistent=False)
        self.reference_logs=reference_logs;self.groups=[];self.boundary_pairs=[]
        self._make_prefixes()
        self.pools.copy_(self.valid)

    def raw(self):
        result=self.features.new_empty((len(self.contexts),self.graph.data.nodes))
        for t,ids in self.graph.ids.items():
            f=self.features[:,ids];h=f[:,:,:32]
            adapted=h+self.adapter[t](h)
            result[:,ids]=self.scorer(torch.cat([adapted,f[:,:,32:]],-1)).squeeze(-1)
        return result

    def _make_prefixes(self):
        base=self.base.detach().cpu().numpy();anchor=self.anchor_mask.cpu().numpy();types=self.graph.data.true_types
        a,b=self.reference_logs
        for mask in [anchor,~anchor]:
            for t in range(3):
                ids=np.flatnonzero(mask&(types==t));order=ids[np.lexsort((ids,-base[ids]))]
                starts=[0,50,100,200];ends=[50,100,200,400]
                for begin,end in zip(starts,ends):
                    band=order[begin:min(end,len(order))]
                    if len(band)>1:self.groups.append(torch.as_tensor(band,device=self.graph.device))
                for cutoff in [50,100,200,400]:
                    if cutoff>=len(order):continue
                    upper=order[max(0,cutoff-8):cutoff];lower=order[cutoff:min(len(order),cutoff+8)]
                    left,right=np.meshgrid(upper,lower,indexing='ij');left=left.ravel();right=right.ravel()
                    agreed=(a[left]>a[right])&(b[left]>b[right])
                    if agreed.any():
                        u=torch.as_tensor(left[agreed],device=self.graph.device);v=torch.as_tensor(right[agreed],device=self.graph.device)
                        self.boundary_pairs.append((u,v,.5*(self.base[u]-self.base[v]).detach()))

    def preservation(self,score):
        terms=[]
        for ids in self.groups:
            ref=F.log_softmax(self.base[ids],0);current=F.log_softmax(score[ids],0)
            terms.append((ref.exp()*(ref-current)).sum().clamp_min(0.))
        band=torch.stack(terms).mean() if terms else score.sum()*0
        pairs=[F.relu(margin-(score[u]-score[v])).mean() for u,v,margin in self.boundary_pairs]
        boundary=torch.stack(pairs).mean() if pairs else score.sum()*0
        return band,boundary

    def components(self,raw=None):
        if raw is None:raw=self.raw()
        centered=torch.zeros_like(raw)
        for t,ids in self.graph.ids.items():
            legal=self.valid[:,ids];count=legal.sum(1,keepdim=True)
            mean=(raw[:,ids]*legal).sum(1,keepdim=True)/count.clamp_min(1)
            centered[:,ids]=torch.where(count>0,raw[:,ids]-mean,torch.zeros_like(raw[:,ids]))
        bounded=centered.tanh()
        if len(self.contexts)>1:
            valid=self.valid[1:];count=valid.sum(0)
            background=(bounded[1:]*valid).sum(0)/count.clamp_min(1)
            background=torch.where(count>0,background,torch.zeros_like(background))
        else:background=torch.zeros_like(bounded[0])
        residual=GLOBAL_BOUND*(.5*bounded[0]+.5*background)
        return self.base+residual,residual,centered

    def context_scores(self,j,raw=None):
        _,_,centered=self.components(raw)
        return self.base+GLOBAL_BOUND*centered[j].tanh()


class RankingTrainer:
    def __init__(self,net):
        self.net=net;self.optimizer=torch.optim.Adam(net.parameters(),lr=DISCOVERY_LR,eps=1e-5);self.updates=0

    def update(self,examples):
        logs=[];device=self.net.graph.device
        for _ in range(DISCOVERY_EPOCHS):
            for e in examples:
                raw=self.net.raw();final_score,_,_=self.net.components(raw);scores=self.net.context_scores(e['context_index'],raw)
                roots=torch.as_tensor(e['roots'],device=device);means=torch.as_tensor(e['means'],device=device,dtype=torch.float32)
                stds=torch.as_tensor(e['stds'],device=device,dtype=torch.float32);types=torch.as_tensor(e['types'],device=device)
                difference=means[:,None]-means[None,:];positive=(difference>1e-8)&(types[:,None]==types[None,:])
                if bool(positive.any()):
                    weights=(difference.abs()/(difference.abs()+stds[:,None]+stds[None,:]+1e-6))[positive]
                    pair=F.softplus(-(scores[roots,None]-scores[None,roots])[positive]);search=(pair*weights).sum()/weights.sum().clamp_min(1e-8)
                else:search=raw.sum()*0
                band,boundary=self.net.preservation(final_score);penalty=raw.square().mean()
                loss=SEARCH_LOSS*search+BAND_KL*band+PREFIX_MARGIN*boundary+RAW_L2*penalty
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite global-rank loss')
                self.optimizer.zero_grad(set_to_none=True);loss.backward();grad=nn.utils.clip_grad_norm_(self.net.parameters(),1.)
                if not torch.isfinite(grad):raise FloatingPointError('Nonfinite global-rank gradient')
                self.optimizer.step();self.updates+=1
                logs.append({'search_pair_loss':float(search.detach()),'band_KL':float(band.detach()),
                    'boundary_margin_loss':float(boundary.detach()),'raw_l2':float(penalty.detach()),'gradient':float(grad)})
        return {**{k:float(np.mean([r[k] for r in logs])) for k in logs[0]},'rank_optimizer_steps':len(logs),
            'discovery_optimizer_updates':self.updates,'same_type_pair_count':sum(e['pair_count'] for e in examples)}


def aggregate_rankings(components):
    probability=components[0]['reference_probability'].astype(np.float64)
    assert all(np.array_equal(c['reference_probability'],probability) for c in components)
    residual=np.mean([c['residual'].astype(float) for c in components],axis=0)
    # Export uses the same float32 base as training, then fixed-window mean correction.
    base=np.log(probability).astype(np.float32).astype(np.float64)
    return base+residual,probability,residual


@torch.no_grad()
def ranking_components(ranker):
    ranker.eval();score,residual,_=ranker.components()
    return {'reference_probability':ranker.reference_probability.cpu().numpy(),'residual':residual.cpu().numpy(),'score':score.cpu().numpy()}

