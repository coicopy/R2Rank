"""第3步：全图类型关系、11维状态特征和HGT编码。"""
from .runtime import *
import networkx as nx
from torch_geometric.nn import HGTConv

class FullGraph:
    def __init__(self,data):
        self.data=data;self.device=data.device;self._batch_edges={}
        self.ids={name:torch.as_tensor(np.flatnonzero(data.true_types==t),device=self.device)
                  for t,name in enumerate(TYPES)}
        self.sizes={name:len(ids) for name,ids in self.ids.items()}
        local=np.zeros(data.nodes,dtype=np.int64)
        for name,ids in self.ids.items():local[ids.cpu().numpy()]=np.arange(len(ids))
        src,dst=np.nonzero(data.adjacency)
        self.edge_dict={}
        for a,source in enumerate(TYPES):
            for b,target in enumerate(TYPES):
                mask=(data.true_types[src]==a)&(data.true_types[dst]==b)
                if source=='mirna' and target!='mirna':relation='regulatory_role'
                elif target=='mirna' and source!='mirna':relation='reverse_regulatory_message'
                else:relation='coexpression'
                key=(source,relation,target)
                self.edge_dict[key]=torch.as_tensor(np.stack([local[src[mask]],local[dst[mask]]]),
                                                    dtype=torch.long,device=self.device)
        self.metadata=(TYPES,list(self.edge_dict))
        assert len(self.edge_dict)==9
        assert sum(e.shape[1] for e in self.edge_dict.values())==2*int(data.adjacency.sum()//2)
        # Check type-local edges reproduce the frozen adjacency, not a new graph.
        rebuilt=np.zeros_like(data.adjacency,dtype=bool)
        for (source,_,target),edge in self.edge_dict.items():
            e=edge.cpu().numpy();s=self.ids[source].cpu().numpy()[e[0]];d=self.ids[target].cpu().numpy()[e[1]]
            rebuilt[s,d]=True
        np.testing.assert_array_equal(rebuilt,data.adjacency)
        self.indices=torch.as_tensor(np.stack([src,dst]),device=self.device)
        self.adj=torch.sparse_coo_tensor(self.indices,torch.ones(len(src),device=self.device),
                                        (data.nodes,data.nodes)).coalesce()
        self.type_masks=torch.as_tensor(np.eye(3,dtype=np.float32)[data.true_types],device=self.device)
        degree=data.adjacency.sum(1);self.degree=torch.as_tensor(degree,dtype=torch.float32,device=self.device)
        self.scale=float(np.log1p(degree.max()))
        by_type=data.adjacency.astype(np.float32)@np.eye(3,dtype=np.float32)[data.true_types]
        core=nx.core_number(nx.from_numpy_array(data.adjacency));core=np.array([core[i] for i in range(data.nodes)])
        static=np.column_stack([np.log1p(by_type)/self.scale,core/max(1,int(core.max()))]).astype(np.float32)
        self.static=torch.as_tensor(static,device=self.device)
        self.manifest={'nodes':data.nodes,'undirected_edges':len(src)//2,'directed_message_edges':len(src),
            'node_type_counts':self.sizes,'canonical_message_channels':[
                {'source':key[0],'relation':key[1],'target':key[2],'messages':int(edge.shape[1])}
                for key,edge in self.edge_dict.items()],
            'all_original_edges_reconstructed_exactly':True,'node_features':FEATURES,
            'new_expression_or_disease_labels':False,'asset_sha256':data.asset_sha256,
            'core_max':int(core.max()),'environment':'unchanged N50 membership-ordered local propagation',
            'semantics':'regulatory endpoint role/reverse message channel; no activation, inhibition or new causal evidence'}

    def batched_edges(self,batch):
        if batch not in self._batch_edges:
            result={}
            for key,edge in self.edge_dict.items():
                offset=torch.arange(batch,device=self.device)[:,None,None]*torch.tensor(
                    [self.sizes[key[0]],self.sizes[key[2]]],device=self.device)[None,:,None]
                result[key]=(edge[None,:,:]+offset).permute(1,0,2).reshape(2,-1)
            self._batch_edges[batch]=result
        return self._batch_edges[batch]

    def features(self,black):
        black=torch.as_tensor(black,dtype=torch.bool,device=self.device)
        if black.ndim==1:black=black[None]
        batch=len(black);white=(~black).float()
        # Three sparse products, each covers all original edges. No model grad needed here.
        white_degrees=torch.stack([torch.sparse.mm(self.adj,(white*self.type_masks[:,t][None]).T).T
                                   for t in range(3)],-1)
        wd=white_degrees.sum(-1)
        x=torch.cat([torch.where(black,1.,-1.)[:,:,None],self.static[None].expand(batch,-1,-1),
                     torch.log1p(white_degrees)/self.scale,
                     ((self.degree[None]-wd)/self.degree.clamp_min(1.)[None])[:,:,None],
                     (black&(wd==1)).float()[:,:,None],
                     black.float().mean(1)[:,None,None].expand(-1,self.data.nodes,1)],-1)
        assert x.shape==(batch,self.data.nodes,len(FEATURES))
        return x,black


class HGTControlPolicy(nn.Module):
    def __init__(self,graph,hidden=32,heads=2):
        super().__init__();self.graph=graph;self.hidden=hidden
        self.inputs=nn.ModuleDict({t:nn.Linear(len(FEATURES),hidden) for t in TYPES})
        self.hgt1=HGTConv(hidden,hidden,graph.metadata,heads=heads)
        self.hgt2=HGTConv(hidden,hidden,graph.metadata,heads=heads)
        self.norm1=nn.ModuleDict({t:nn.LayerNorm(hidden) for t in TYPES})
        self.norm2=nn.ModuleDict({t:nn.LayerNorm(hidden) for t in TYPES})
        self.actor=nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.critic=nn.Sequential(nn.Linear(3*hidden+1,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01);nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight,gain=1.);nn.init.zeros_(self.critic[-1].bias)

    def forward(self,black):
        g=self.graph;x,black=g.features(black);batch=len(black)
        xdict={t:F.gelu(self.inputs[t](x[:,ids].reshape(-1,len(FEATURES)))) for t,ids in g.ids.items()}
        edges=g.batched_edges(batch)
        h=self.hgt1(xdict,edges);h={t:F.gelu(self.norm1[t](h[t])) for t in TYPES}
        h=self.hgt2(h,edges);h={t:F.gelu(self.norm2[t](h[t])) for t in TYPES}
        local_logits={t:self.actor(h[t]).reshape(batch,g.sizes[t]) for t in TYPES}
        logits=x.new_zeros(batch,g.data.nodes)
        for t,ids in g.ids.items():logits[:,ids]=local_logits[t]
        pooled=torch.cat([h[t].reshape(batch,g.sizes[t],self.hidden).mean(1) for t in TYPES]+
                          [black.float().mean(1,keepdim=True)],1)
        value=self.critic(pooled).squeeze(-1)
        logits=logits.masked_fill(black,-torch.inf)
        if bool(black.all(1).any()):raise ValueError('Terminal state has no action distribution')
        return logits,value

    @torch.no_grad()
    def act(self,black,sample=True):
        logits,value=self(black)
        distribution=torch.distributions.Categorical(logits=logits)
        action=distribution.sample() if sample else logits.argmax(-1)
        return int(action[0]),float(distribution.log_prob(action)[0]),float(value[0])

