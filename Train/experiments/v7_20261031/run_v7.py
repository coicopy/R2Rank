"""Unified trainable multi-scale/structural R; no type-specific score splice.

Uses the V5 runner as a fixed training/evaluation harness. Only its ranker
factory and trainer diagnostics are replaced in memory; source files unchanged.
"""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/v5_20261031'))
import run_v5 as harness
from run_v5 import np,pd,sp,torch,nn,F,write_json,sha,TYPES
from scipy.sparse.linalg import eigsh

CONFIG={**harness.CONFIG,
 'version':'V7 unified trainable multi-scale structural ranker',
 'initialization':'seeded new encoder; zero output head starts exactly from the same frozen AB reference score',
 'geometry':'8 leading adjacency eigenvector magnitudes plus degree-normalized principal magnitude; standardized per frozen graph',
 'scales':[0,1,2],'propagator':'symmetric-normalized A+I',
 'fusion':'learned node/context/type-conditioned scale attention and learned structural gate',
 'same_formula_for_all_RNA_types':True,'type_specific_postprocessing':False,
 'rank_slot_calibration':False,'manual_spectral_score_weight':False,
 'trainable_parts':['three scale projections','spectral-feature projection','type embedding',
   'scale gate','structure gate','shared ranking head','reference coefficient','global type offsets'],
 'frozen_parts':['AB HGT/PPO parameters','AB reference features','graph topology'],
 'method_inspiration':{
   'multi_scale':'https://proceedings.mlr.press/v80/xu18c.html',
   'structural_encoding':'https://papers.nips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html'},
 'not_claimed':['exact GraphGPS implementation','new spectral encoding theory','biological causal relation','established novelty'],
}
harness.CONFIG.clear();harness.CONFIG.update(CONFIG)
GEOMETRY={}

def geometry(graph):
 key=graph.data.asset_sha256
 if key not in GEOMETRY:
  a=sp.csr_matrix(graph.data.adjacency.astype(np.float64));n=a.shape[0]
  values,vectors=eigsh(a,k=8,which='LA',v0=np.ones(n),tol=1e-8)
  order=np.argsort(values)[::-1];values=values[order];vectors=np.abs(vectors[:,order])
  degree=np.asarray(a.sum(1)).ravel()
  raw=np.column_stack([np.log1p(vectors*np.sqrt(n)),
      np.log1p(vectors[:,0]/np.sqrt(np.maximum(degree,1))*np.sqrt(n))])
  features=((raw-raw.mean(0))/np.maximum(raw.std(0),1e-6)).clip(-5,5).astype(np.float32)
  loop=a+sp.eye(n);d=np.asarray(loop.sum(1)).ravel()
  propagation=sp.diags(1/np.sqrt(d))@loop@sp.diags(1/np.sqrt(d))
  np.testing.assert_allclose(features.mean(0),0,atol=.02)
  assert np.isfinite(features).all()
  GEOMETRY[key]=(features,propagation.tocsr(),values)
 return GEOMETRY[key]

class MultiScaleRanker(harness.GlobalRanker):
 def __init__(self,legacy):
  super().__init__(legacy)
  del self.adapter;del self.scorer
  g=self.graph;struct,prop,eigenvalues=geometry(g);n=g.data.nodes;c=len(self.contexts)
  # The operator is fixed, but every view projection and fusion gate is trained.
  hidden=self.features[:,:,:32].detach().cpu().numpy()
  h0=hidden;h1=np.stack([prop@x for x in h0]);h2=np.stack([prop@x for x in h1])
  views=np.stack([h0,h1,h2],axis=2).astype(np.float32)
  self.register_buffer('multi_scale_views',torch.as_tensor(views,device=g.device),persistent=False)
  self.register_buffer('spectral_features',torch.as_tensor(struct,device=g.device),persistent=False)
  self.scale_projection=nn.ModuleList([nn.Sequential(nn.Linear(32,32),nn.GELU(),nn.LayerNorm(32)) for _ in range(3)])
  self.structure_projection=nn.Sequential(nn.Linear(9,32),nn.GELU(),nn.LayerNorm(32))
  self.type_embedding=nn.Embedding(3,8)
  gate_input=32*4+4+8
  self.scale_gate=nn.Sequential(nn.Linear(gate_input,32),nn.GELU(),nn.Linear(32,3))
  self.structure_gate=nn.Sequential(nn.Linear(gate_input,32),nn.GELU(),nn.Linear(32,1))
  self.output_head=nn.Sequential(nn.Linear(44,64),nn.GELU(),nn.Linear(64,1))
  nn.init.zeros_(self.output_head[-1].weight);nn.init.zeros_(self.output_head[-1].bias)
  self.eigenvalues=eigenvalues.tolist()

 def encode(self):
  c,n,_,_=self.multi_scale_views.shape
  scales=torch.stack([p(self.multi_scale_views[:,:,j]) for j,p in enumerate(self.scale_projection)],dim=2)
  structural=self.structure_projection(self.spectral_features)[None].expand(c,-1,-1)
  typ=self.type_embedding(self.node_types)[None].expand(c,-1,-1)
  auxiliary=self.features[:,:,32:]
  gate_input=torch.cat([scales.flatten(2),structural,auxiliary,typ],-1)
  attention=self.scale_gate(gate_input).softmax(-1)
  local=(scales*attention[:,:,:,None]).sum(2)
  structure_weight=self.structure_gate(gate_input).sigmoid()
  mixed=(1-structure_weight)*local+structure_weight*structural
  return torch.cat([mixed,auxiliary,typ],-1),attention,structure_weight

 def raw(self):return self.output_head(self.encode()[0]).squeeze(-1)

 @torch.no_grad()
 def gate_summary(self):
  _,attention,weight=self.encode()
  result={f'hop{j}_weight':float(attention[:,:,j].mean()) for j in range(3)}
  result['structure_weight']=float(weight.mean())
  for t,ids in self.graph.ids.items():result[t+'_structure_weight']=float(weight[:,ids].mean())
  return result

old_trainer=harness.Trainer
class Trainer(old_trainer):
 def update(self,examples):
  result=super().update(examples);result.update(self.net.gate_summary());return result

old_check=harness.check
def check(graph,out):
 old_check(graph,out)
 proposer,net,background,provenance,refs=harness.build(graph,2026)
 trainer=Trainer(net)
 watched=['scale_gate.0.weight','structure_gate.0.weight','structure_projection.0.weight']
 before={name:p.detach().clone() for name,p in net.named_parameters() if name in watched}
 examples,record=harness.matched_search(proposer,net,2026,1);trainer.update(examples)
 after=dict(net.named_parameters())
 changes={name:float((after[name].detach()-value).abs().max()) for name,value in before.items()}
 assert all(value>0 for value in changes.values()),changes
 feature=net.features.detach().clone()
 # Perturb the structural inputs to verify the trained computation can use them.
 with torch.no_grad():
  original=net.raw().clone();saved=net.spectral_features.clone()
  net.spectral_features.zero_();perturbed=net.raw().clone();net.spectral_features.copy_(saved)
 effect=float((original-perturbed).abs().max())
 assert effect>1e-6;assert torch.equal(feature,net.features)
 record=json.loads((out/'preflight_checks.json').read_text())
 record.update({'new_encoder_parameter_changes':changes,'structural_input_sensitivity':effect,
   'same_architecture_for_all_types':True,'manual_mRNA_score_fusion':False,
   'multi_scale_shape':list(net.multi_scale_views.shape),'learned_gates':net.gate_summary(),
   'trainable_parameter_count':sum(p.numel() for p in net.parameters()),'geometry_eigenvalues':net.eigenvalues})
 write_json(out/'preflight_checks.json',record)
 print(json.dumps({'phase':'multiscale_check','passed':True,'parameter_changes':changes,'structural_input_effect':effect}),flush=True)

old_evaluate=harness.evaluate_all
def evaluate(data,scores,out):
 old_evaluate(data,scores,out)
 for file in ['metrics_per_seed.csv','curves_per_seed.csv','metrics_mean_sd.csv','type_composition.csv',
              'comparison_to_paper_estimates.csv','mean_precision_Top500_1000.csv']:
  p=out/file;frame=pd.read_csv(p)
  if 'method' in frame:frame['method']=frame.method.replace({'V5':'V7'})
  frame.to_csv(p,index=False,encoding='utf-8-sig')
 p=out/'paired_hit_changes.csv';frame=pd.read_csv(p).rename(columns={'V5':'V7'});frame.to_csv(p,index=False,encoding='utf-8-sig')

harness.GlobalRanker=MultiScaleRanker
harness.Trainer=Trainer
harness.check=check
harness.evaluate_all=evaluate

if __name__=='__main__':harness.main()
