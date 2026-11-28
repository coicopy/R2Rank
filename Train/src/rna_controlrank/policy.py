"""第4步：类型分配策略、参考A与参考B的网络结构。"""
from .runtime import *
from .graph_encoder import HGTControlPolicy

class TypeWarmupPolicy(HGTControlPolicy):
    def __init__(self,graph,hidden=32,heads=2):
        super().__init__(graph,hidden,heads)
        self.type_head=nn.Sequential(nn.Linear(3*hidden+1,64),nn.Tanh(),nn.Linear(64,3))
        self.within_actor=nn.ModuleDict({t:nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),
                                                       nn.Linear(hidden,1)) for t in TYPES})
        # Exact warm-start: no random type offset or within-type perturbation.
        for head in [self.type_head,*self.within_actor.values()]:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def distribution_parts(self,black):
        g=self.graph;x,black=g.features(black);batch=len(black)
        if bool(black.all(1).any()):raise ValueError('Terminal state has no legal action')
        h={t:F.gelu(self.inputs[t](x[:,ids].reshape(-1,len(FEATURES)))) for t,ids in g.ids.items()}
        edges=g.batched_edges(batch)
        h=self.hgt1(h,edges);h={t:F.gelu(self.norm1[t](h[t])) for t in TYPES}
        h=self.hgt2(h,edges);h={t:F.gelu(self.norm2[t](h[t])) for t in TYPES}
        pooled=torch.cat([h[t].reshape(batch,g.sizes[t],self.hidden).mean(1) for t in TYPES]+
                         [black.float().mean(1,keepdim=True)],1)
        offsets=self.type_head(pooled);mass=[];conditional={};active=[]
        for j,t in enumerate(TYPES):
            legal=~black[:,g.ids[t]];present=legal.any(1);active.append(present)
            base=self.actor(h[t]).reshape(batch,g.sizes[t])
            local=base+self.within_actor[t](h[t]).reshape(batch,g.sizes[t])
            # Never normalize an all -inf vector: empty types have zero mass.
            base_safe=base.masked_fill(~legal,-torch.inf)
            base_safe=torch.where(present[:,None],base_safe,torch.zeros_like(base_safe))
            local_safe=local.masked_fill(~legal,-torch.inf)
            local_safe=torch.where(present[:,None],local_safe,torch.zeros_like(local_safe))
            mass.append(torch.logsumexp(base_safe,1).masked_fill(~present,-torch.inf)+offsets[:,j])
            conditional[t]=F.log_softmax(local_safe,1).masked_fill(~legal,-torch.inf)
        type_log_prob=F.log_softmax(torch.stack(mass,1),1)
        joint=x.new_full((batch,g.data.nodes),-torch.inf)
        for j,t in enumerate(TYPES):joint[:,g.ids[t]]=type_log_prob[:,j,None]+conditional[t]
        return joint,self.critic(pooled).squeeze(-1),type_log_prob,conditional

    def forward(self,black):
        logprob,value,_,_=self.distribution_parts(black)
        return logprob,value


class ReferenceAPolicy(TypeWarmupPolicy):
    def distribution_parts(self,black):
        g=self.graph;x,black=g.features(black);batch=len(black)
        if bool(black.all(1).any()):raise ValueError('Terminal state has no action distribution')
        h={t:F.gelu(self.inputs[t](x[:,ids].reshape(-1,len(FEATURES)))) for t,ids in g.ids.items()}
        edges=g.batched_edges(batch)
        h=self.hgt1(h,edges);h={t:F.gelu(self.norm1[t](h[t])) for t in TYPES}
        h=self.hgt2(h,edges);h={t:F.gelu(self.norm2[t](h[t])) for t in TYPES}
        pooled=torch.cat([h[t].reshape(batch,g.sizes[t],self.hidden).mean(1) for t in TYPES]+
                         [black.float().mean(1,keepdim=True)],1)
        active=[];conditional={}
        for t in TYPES:
            legal=~black[:,g.ids[t]];present=legal.any(1);active.append(present)
            score=(self.actor(h[t])+self.within_actor[t](h[t])).reshape(batch,g.sizes[t])
            safe=score.masked_fill(~legal,-torch.inf)
            safe=torch.where(present[:,None],safe,torch.zeros_like(safe))
            conditional[t]=F.log_softmax(safe,1).masked_fill(~legal,-torch.inf)
        # No logsumexp(shared actor) baseline in the type gate.
        type_logits=self.type_head(pooled).masked_fill(~torch.stack(active,1),-torch.inf)
        type_lp=F.log_softmax(type_logits,1)
        joint=x.new_full((batch,g.data.nodes),-torch.inf)
        for j,t in enumerate(TYPES):joint[:,g.ids[t]]=type_lp[:,j,None]+conditional[t]
        return joint,self.critic(pooled).squeeze(-1),type_lp,conditional


class ReferenceBPolicy(ReferenceAPolicy):
    def __init__(self,graph,hidden=32,heads=2):
        super().__init__(graph,hidden,heads)
        self.ranking_head=nn.Sequential(nn.Linear(hidden+2,hidden),nn.Tanh(),nn.Linear(hidden,1))
        nn.init.zeros_(self.ranking_head[-1].weight);nn.init.zeros_(self.ranking_head[-1].bias)
        self.register_buffer('anchor_mask',torch.zeros(graph.data.nodes,dtype=torch.bool,device=graph.device),persistent=False)

    def set_anchor(self,anchor):
        assert len(np.unique(anchor))==500
        self.anchor_mask.zero_();self.anchor_mask[torch.as_tensor(anchor,device=self.graph.device)]=True

    def details(self,black):
        g=self.graph;x,black=g.features(black);batch=len(black)
        if bool(black.all(1).any()):raise ValueError('Terminal state has no action distribution')
        h={t:F.gelu(self.inputs[t](x[:,ids].reshape(-1,len(FEATURES)))) for t,ids in g.ids.items()}
        h=self.hgt1(h,g.batched_edges(batch));h={t:F.gelu(self.norm1[t](h[t])) for t in TYPES}
        h=self.hgt2(h,g.batched_edges(batch));h={t:F.gelu(self.norm2[t](h[t])) for t in TYPES}
        pooled=torch.cat([h[t].reshape(batch,g.sizes[t],self.hidden).mean(1) for t in TYPES]+[black.float().mean(1,keepdim=True)],1)
        active=[];conditional={}
        for t in TYPES:
            legal=~black[:,g.ids[t]];present=legal.any(1);active.append(present)
            scores=(self.actor(h[t])+self.within_actor[t](h[t])).reshape(batch,g.sizes[t])
            safe=scores.masked_fill(~legal,-torch.inf)
            safe=torch.where(present[:,None],safe,torch.zeros_like(safe))
            conditional[t]=F.log_softmax(safe,1).masked_fill(~legal,-torch.inf)
        active=torch.stack(active,1);count=active.sum(1,keepdim=True)
        raw=F.log_softmax(self.type_head(pooled).masked_fill(~active,-torch.inf),1)
        uniform_log=-count.float().log().expand_as(raw)
        safe_lp=torch.logaddexp(raw+float(np.log(1-EPSILON)),uniform_log+float(np.log(EPSILON))).masked_fill(~active,-torch.inf)
        joint=x.new_full((batch,g.data.nodes),-torch.inf)
        for j,t in enumerate(TYPES):joint[:,g.ids[t]]=safe_lp[:,j,None]+conditional[t]
        return joint,self.critic(pooled).squeeze(-1),safe_lp,conditional,raw,h

    def distribution_parts(self,black):return self.details(black)[:4]

    def rank_from_hidden(self,h,black):
        black=torch.as_tensor(black,dtype=torch.bool,device=self.graph.device)
        if black.ndim==1:black=black[None]
        batch=len(black);coverage=black.float().mean(1)
        result=torch.empty((batch,self.graph.data.nodes),device=self.graph.device)
        for t,ids in self.graph.ids.items():
            n=len(ids);hidden=h[t].reshape(batch,n,self.hidden)
            features=torch.cat([hidden,self.anchor_mask[ids].float()[None,:,None].expand(batch,-1,-1),
                coverage[:,None,None].expand(-1,n,1)],-1)
            result[:,ids]=self.ranking_head(features).squeeze(-1)
        return result

    def ranking_logits(self,black):
        details=self.details(black)
        return self.rank_from_hidden(details[5],black)

