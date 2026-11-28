"""V5 pilot: unconstrained R corrections and cross-type rollout comparisons.

Existing src/, models/, data/ and results are read-only inputs. Biomarker labels
are loaded only in evaluate_all(), after every requested training run finishes.
"""
from pathlib import Path
import argparse, copy, hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.runtime import *
from rna_controlrank.data import Data
from rna_controlrank.graph_encoder import FullGraph
from rna_controlrank.references import prepare_references
from rna_controlrank.ranker import RNARanker
from rna_controlrank.shared_rollout import matched_search

CONFIG={
 'version':'V5.0 global search ranker', 'cycles':30,'window':10,
 'learning_rate':3e-4,'epochs_per_cycle':4,'within_pair_weight':1.,
 'cross_pair_weight':.5,'within_teacher_weight':.02,'head_teacher_weight':.02,
 'correction_l2':.001,'teacher_temperature':2.,'reference_head_nodes':100,
 'correction_bound':None,'type_bias':'learned, zero-sum',
 'reference_coefficient':'learned positive scalar, starts at 1',
 'pair_group_balancing':'equal mean per observed ordered type pair',
 'search':{'candidates':22,'contexts':'same up to five saved reachable contexts',
           'plans':3,'continuation_steps':2,'continuation_provider':'A'},
 'new_PPO_updates':0,'new_expression_data':False,'known_labels_in_training':False,
 'initialization':'same saved random R initialization as original AB final model',
 'selection':'fixed last ten cycles, no metric-based checkpoint or seed selection',
 'paper_target':'descriptive digitized paper curves, not exact rerun baseline',
}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def preserved_hashes():
 paths=[]
 for folder in ['src','models','data','results/rankings','results/components']:
  paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 return {str(p.relative_to(ROOT)):sha(p) for p in paths}

class GlobalRanker(RNARanker):
 def __init__(self,legacy):
  super().__init__(legacy.graph,legacy.anchor_mask.nonzero().flatten().cpu().numpy(),
    legacy.contexts,legacy.features,legacy.reference_probability.cpu().numpy(),legacy.reference_logs)
  self.load_state_dict(legacy.state_dict())
  self.type_bias=nn.Parameter(torch.zeros(3,device=self.graph.device))
  self.log_reference_scale=nn.Parameter(torch.zeros((),device=self.graph.device))
  self.register_buffer('node_types',torch.as_tensor(self.graph.data.true_types,device=self.graph.device),persistent=False)
  self.register_buffer('reference_head',torch.argsort(self.base,descending=True)[:CONFIG['reference_head_nodes']],persistent=False)

 def center(self,raw):
  centered=torch.zeros_like(raw)
  for t,ids in self.graph.ids.items():
   legal=self.valid[:,ids];count=legal.sum(1,keepdim=True)
   mean=(raw[:,ids]*legal).sum(1,keepdim=True)/count.clamp_min(1)
   centered[:,ids]=torch.where(count>0,raw[:,ids]-mean,torch.zeros_like(raw[:,ids]))
  return centered

 def calibration(self):
  # No fixed type mass is imposed on the resulting global scores.
  return self.log_reference_scale.clamp(-2,2).exp(),(self.type_bias-self.type_bias.mean())[self.node_types]

 def components(self,raw=None):
  centered=self.center(self.raw() if raw is None else raw)
  if len(self.contexts)>1:
   legal=self.valid[1:];count=legal.sum(0)
   background=(centered[1:]*legal).sum(0)/count.clamp_min(1)
   background=torch.where(count>0,background,torch.zeros_like(background))
  else:background=torch.zeros_like(centered[0])
  scale,bias=self.calibration()
  correction=.5*centered[0]+.5*background+bias
  return scale*self.base+correction,correction,centered

 def context_scores(self,j,raw=None):
  scale,bias=self.calibration()
  return scale*self.base+self.center(self.raw() if raw is None else raw)[j]+bias

 def teacher_losses(self,score):
  temperature=CONFIG['teacher_temperature'];terms=[]
  for _,ids in self.graph.ids.items():
   ref=F.log_softmax(self.base[ids]/temperature,0)
   cur=F.log_softmax(score[ids]/temperature,0)
   terms.append((ref.exp()*(ref-cur)).sum().clamp_min(0)*temperature**2)
  ids=self.reference_head
  ref=F.log_softmax(self.base[ids]/temperature,0)
  cur=F.log_softmax(score[ids]/temperature,0)
  return torch.stack(terms).mean(),(ref.exp()*(ref-cur)).sum().clamp_min(0)*temperature**2

class Trainer:
 def __init__(self,net):
  self.net=net;self.optimizer=torch.optim.Adam(net.parameters(),lr=CONFIG['learning_rate'],eps=1e-5)
  self.steps=0

 def update(self,examples):
  self.net.train();logs=[]
  for _ in range(CONFIG['epochs_per_cycle']):
   for e in examples:
    raw=self.net.raw();final,correction,_=self.net.components(raw)
    scores=self.net.context_scores(e['context_index'],raw)
    roots=torch.as_tensor(e['roots'],device=scores.device)
    types=self.net.node_types[roots]
    means=torch.as_tensor(e['means'],device=scores.device,dtype=torch.float32)
    stds=torch.as_tensor(e['stds'],device=scores.device,dtype=torch.float32)
    diff=means[:,None]-means[None,:];positive=diff>1e-8
    reliability=diff.abs()/(diff.abs()+stds[:,None]+stds[None,:]+1e-6)
    losses=F.softplus(-(scores[roots,None]-scores[None,roots]))
    within=[];cross=[]
    for a in range(3):
     for b in range(3):
      mask=positive&(types[:,None]==a)&(types[None,:]==b)
      if bool(mask.any()):
       value=(losses[mask]*reliability[mask]).sum()/reliability[mask].sum().clamp_min(1e-8)
       (within if a==b else cross).append(value)
    zero=raw.sum()*0
    same=torch.stack(within).mean() if within else zero
    other=torch.stack(cross).mean() if cross else zero
    teacher,head=self.net.teacher_losses(final)
    penalty=correction.square().mean()
    loss=(CONFIG['within_pair_weight']*same+CONFIG['cross_pair_weight']*other+
          CONFIG['within_teacher_weight']*teacher+CONFIG['head_teacher_weight']*head+
          CONFIG['correction_l2']*penalty)
    if not torch.isfinite(loss):raise FloatingPointError('Non-finite V5 loss')
    self.optimizer.zero_grad(set_to_none=True);loss.backward()
    grad=nn.utils.clip_grad_norm_(self.net.parameters(),1.)
    if not torch.isfinite(grad):raise FloatingPointError('Non-finite V5 gradient')
    self.optimizer.step();self.steps+=1
    logs.append({'loss':float(loss.detach()),'within_pair_loss':float(same.detach()),
       'cross_pair_loss':float(other.detach()),'teacher_kl':float(teacher.detach()),
       'head_kl':float(head.detach()),'correction_l2':float(penalty.detach()),'gradient':float(grad)})
  return {k:float(np.mean([v[k] for v in logs])) for k in logs[0]}

def comparison_counts(examples,data):
 same=cross=0
 for e in examples:
  t=data.true_types[e['roots']];pos=e['means'][:,None]>e['means'][None,:]+1e-8
  same+=int((pos&(t[:,None]==t[None,:])).sum())
  cross+=int((pos&(t[:,None]!=t[None,:])).sum())
 return same,cross

def build(graph,seed):
 seed_all(seed)
 proposer,legacy,anchor,contexts,background,provenance,references=prepare_references(graph,seed)
 net=GlobalRanker(legacy).to(graph.device)
 np.testing.assert_allclose(net.components()[0].detach().cpu(),legacy.base.cpu(),atol=1e-6)
 return proposer,net,background,provenance,references

def check(graph,out):
 proposer,net,background,provenance,refs=build(graph,2026)
 frozen=[copy.deepcopy(m.state_dict()) for m in refs]
 params=copy.deepcopy(net.state_dict());trainer=Trainer(net)
 examples,record=matched_search(proposer,net,2026,1)
 same,cross=comparison_counts(examples,graph.data)
 assert same>0 and cross>0 and record['simulation_calls']<=160*len(net.contexts)
 summary=trainer.update(examples)
 assert any(not torch.equal(v,net.state_dict()[k]) for k,v in params.items())
 assert all(all(torch.equal(v,m.state_dict()[k]) for k,v in d.items()) for m,d in zip(refs,frozen))
 score,correction,_=net.components();assert torch.isfinite(score).all()
 # A realizable head output can exceed the old +/-0.5 ceiling; restore it afterwards.
 backup=net.type_bias.detach().clone()
 with torch.no_grad():net.type_bias.copy_(torch.tensor([3.,0.,-3.],device=graph.device))
 assert float(net.components()[1].detach().abs().max())>2
 with torch.no_grad():net.type_bias.copy_(backup)
 result={'passed':True,'nodes':graph.data.nodes,'backgrounds':len(net.contexts),
  'simulation_calls':record['simulation_calls'],'same_type_pairs':same,'cross_type_pairs':cross,
  'parameter_update_verified':True,'references_unchanged':True,'correction_ceiling_removed':True,
  'no_evaluation_labels_loaded':True,'finite_loss_and_gradients':True,'update':summary,
  'gpu':torch.cuda.get_device_name(0) if graph.device.type=='cuda' else None}
 write_json(out/'preflight_checks.json',result);emit(result)

def train_one(graph,seed,out):
 out.mkdir(parents=True,exist_ok=False)
 proposer,net,background,provenance,refs=build(graph,seed);trainer=Trainer(net)
 features_before=net.features.detach().clone();frozen=[copy.deepcopy(m.state_dict()) for m in refs]
 write_json(out/'config.json',{**CONFIG,'seed':seed,'provenance':provenance})
 write_json(out/'background_contexts.json',background)
 calls=same_total=cross_total=0;start=time.perf_counter();selected=[]
 if graph.device.type=='cuda':torch.cuda.reset_peak_memory_stats(graph.device)
 with (out/'training_log.jsonl').open('w',encoding='utf-8') as log:
  for cycle in range(1,CONFIG['cycles']+1):
   examples,record=matched_search(proposer,net,seed,cycle)
   same,cross=comparison_counts(examples,graph.data)
   update=trainer.update(examples);calls+=record['simulation_calls'];same_total+=same;cross_total+=cross
   record.update({'seed':seed,'cycle':cycle,'same_type_pairs':same,'cross_type_pairs':cross,'update':update})
   log.write(json.dumps(record)+'\n');log.flush()
   with torch.no_grad():
    score,correction,_=net.components()
    component={'score':score.cpu().numpy(),'correction':correction.cpu().numpy(),
      'reference_scale':float(net.calibration()[0]),'type_bias':net.type_bias.cpu().numpy()}
   if cycle>CONFIG['cycles']-CONFIG['window']:selected.append(component)
   if cycle%5==0:
    progress={'seed':seed,'cycle':cycle,'loss':update['loss'],'reference_scale':component['reference_scale'],
      'type_bias':component['type_bias'].tolist(),'maximum_correction':float(np.abs(component['correction']).max()),
      'simulation_calls':calls,'seconds':time.perf_counter()-start}
    write_json(out/'progress.json',progress);emit(progress)
  score=np.mean([c['score'].astype(np.float64) for c in selected],axis=0)
  np.savez(out/'final_components.npz',score=score,
    correction=np.mean([c['correction'] for c in selected],axis=0),base=net.base.cpu().numpy(),
    type_bias=np.stack([c['type_bias'] for c in selected]),reference_scale=[c['reference_scale'] for c in selected])
  torch.save({'model':net.state_dict(),'config':CONFIG,'seed':seed,'asset_sha256':graph.data.asset_sha256},out/'checkpoint.pt')
 assert torch.equal(features_before,net.features)
 assert all(all(torch.equal(v,m.state_dict()[k]) for k,v in d.items()) for m,d in zip(refs,frozen))
 summary={'seed':seed,'cycles':CONFIG['cycles'],'optimizer_steps':trainer.steps,'simulation_calls':calls,
  'same_type_pairs':same_total,'cross_type_pairs':cross_total,'seconds':time.perf_counter()-start,
  'frozen_references_and_features_unchanged':True,'known_labels_loaded_during_training':False,
  'peak_gpu_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3 if graph.device.type=='cuda' else None}
 write_json(out/'training_summary.json',summary)
 return score

def evaluate_all(data,scores,out):
 from rna_controlrank.evaluation import load_labels
 labels=load_labels(data);rows=[];curves=[];composition=[]
 for seed,score in scores.items():
  order=np.lexsort((np.arange(data.nodes),-score))
  frame=data.mapping.iloc[order].copy();frame.insert(0,'rank',np.arange(1,data.nodes+1))
  frame['ranking_score']=score[order];frame['known_label_evaluation_only']=labels[order]
  frame.to_csv(out/f'seed{seed}'/'rna_ranking.csv',index=False,encoding='utf-8-sig')
  old=pd.read_csv(ROOT/f'results/rankings/seed{seed}.csv')
  for method,ids in [('V5',order),('V45_AB',old.compact_id.to_numpy())]:
   for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
    subset=ids if scope=='all' else ids[data.true_types[ids]==TYPES.index(scope)]
    denominator=941 if scope=='all' else int(labels[data.true_types==TYPES.index(scope)].sum())
    hits=np.cumsum(labels[subset[:cap]])
    for k,h in enumerate(hits,1):
     record={'method':method,'seed':seed,'scope':scope,'top_k':k,'hits':int(h),
             'precision':h/k,'recall':h/denominator,'f1':2*h/(k+denominator)}
     curves.append(record)
     if (scope=='all' and k in [100,500,900,1000]) or k==cap:rows.append(record)
   for k in [100,500,900,1000]:
    for t,name in enumerate(TYPES):
     chosen=ids[:k];selected=chosen[data.true_types[chosen]==t]
     composition.append({'method':method,'seed':seed,'top_k':k,'rna_type':name,'count':len(selected),'hits':int(labels[selected].sum())})
 df=pd.DataFrame(rows);df.to_csv(out/'metrics_per_seed.csv',index=False,encoding='utf-8-sig')
 curve=pd.DataFrame(curves);curve.to_csv(out/'curves_per_seed.csv',index=False,encoding='utf-8-sig')
 mean=df.groupby(['method','scope','top_k'])[['hits','precision','recall','f1']].agg(['mean','std'])
 mean.columns=['_'.join(c) for c in mean.columns];mean=mean.reset_index()
 mean.to_csv(out/'metrics_mean_sd.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(composition).to_csv(out/'type_composition.csv',index=False,encoding='utf-8-sig')
 paper=pd.read_csv(ROOT/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
 comparison=[]
 for row in mean.itertuples():
  for target in ['HATZFS','RDDriver']:
   p=paper[(paper.method==target)&(paper.scope==row.scope)].sort_values('top_k')
   value=float(np.interp(row.top_k,p.top_k,p.mean_precision))
   comparison.append({'method':row.method,'scope':row.scope,'top_k':row.top_k,'precision':row.precision_mean,
    'paper_method':target,'paper_precision_estimate':value,'difference_pp':100*(row.precision_mean-value),
    'reference_data_kind':'digitized paper figure estimate, descriptive comparison'})
 pd.DataFrame(comparison).to_csv(out/'comparison_to_paper_estimates.csv',index=False,encoding='utf-8-sig')
 paired=df[df.scope=='all'].pivot(index=['seed','top_k'],columns='method',values='hits').reset_index()
 paired['delta_hits']=paired.V5-paired.V45_AB
 paired.to_csv(out/'paired_hit_changes.csv',index=False,encoding='utf-8-sig')
 tail=curve[(curve.scope=='all')&curve.top_k.between(500,1000)].groupby(['method','seed']).precision.mean().reset_index()
 tail.to_csv(out/'mean_precision_Top500_1000.csv',index=False,encoding='utf-8-sig')
 emit({'phase':'evaluation_complete','overall':mean[mean.scope=='all'].to_dict('records'),
       'paired_delta_hits':paired.to_dict('records')})

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['check','train'],required=True)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[2026,2027,2028]);args=p.parse_args()
 args.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
 before=preserved_hashes();write_json(args.out/'preserved_inputs_before.json',before)
 write_json(args.out/'protocol.json',{**CONFIG,'seeds':args.seeds,'script_sha256':sha(__file__),
   'evaluation_status':'exploratory extension of an already inspected benchmark',
   'no_old_results_overwritten':True,'mode':args.mode})
 data=Data('cuda:0' if torch.cuda.is_available() else 'cpu');graph=FullGraph(data)
 if args.mode=='check':check(graph,args.out)
 else:
  scores={seed:train_one(graph,seed,args.out/f'seed{seed}') for seed in args.seeds}
  evaluate_all(data,scores,args.out)
 after=preserved_hashes();assert before==after
 write_json(args.out/'preservation_checks.json',{'passed':True,'old_files_unchanged':len(before),'no_input_changes':True})

if __name__=='__main__':main()
