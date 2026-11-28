"""Coverage-stratified search supervision + global distribution trust region.

Uses the uniform V7 encoder for every RNA type. No label-driven type weights,
manual rank slots, post-hoc structural score fusion or TopK-specific objective.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_v7 as previous
from run_v7 import harness,np,pd,sp,torch,nn,F,write_json,sha,TYPES
from rna_controlrank.environment import Simulator
import rna_controlrank.references as references_module

CONFIG={**harness.CONFIG,'version':'V8 coverage-aware unified structural ranker',
 'coverage_targets':[0,.25,.5,.75,.9],
 'coverage_path_sources':['all-node random legal order','historical-candidate-first then remaining random nodes'],
 'background_selection':'closest distinct reachable nonterminal states; actual coverage recorded',
 'reference_head_nodes':None,'TopK_specific_preservation':False,
 'head_teacher_weight':.2,'global_KL_target':.03,'dual_update_rate':.5,
 'dual_multiplier_initial':.2,'dual_multiplier_max':10.,
 'global_teacher':'full-node softened AB reference distribution, not conditional within a selected head',
 'trust_interpretation':'adaptive regularization target, not a guaranteed hard KL constraint',
 'single_seed_independent_methods':False,
 'known_labels_used_for_protocol_design':'prior benchmark outcomes observed; no labels enter optimization',
 'implementation_sources':{'v8':sha(__file__),'v7':sha(previous.__file__),'training_harness':sha(harness.__file__)},
}
harness.CONFIG.clear();harness.CONFIG.update(CONFIG)

def trajectory(data,order):
 sim=Simulator(data);states=[sim.black.copy()];paths=[0];actions=[]
 for node in order:
  if sim.black[node]:continue
  before=sim.black.copy()
  sim.transition(sim.black,int(node));actions.append(int(node))
  if sim.black.all():break
  states.append(sim.black.copy());paths.append(len(actions))
 return states,paths,actions

def make_contexts(data,anchor,seed):
 rng=np.random.default_rng(seed+87031);random_order=rng.permutation(data.nodes)
 remaining=np.setdiff1d(np.arange(data.nodes),anchor)
 anchored=np.r_[anchor,rng.permutation(remaining)]
 histories=[trajectory(data,random_order),trajectory(data,anchored)]
 contexts=[{'name':'initial','black':np.zeros(data.nodes,dtype=bool),'path':[]}]
 used={contexts[0]['black'].tobytes()};report=[]
 for j,target in enumerate(CONFIG['coverage_targets'][1:]):
  source=j%2;states,path_lengths,actions=histories[source]
  cover=np.array([x.mean() for x in states]);order=np.argsort(abs(cover-target),kind='stable')
  chosen=next(int(i) for i in order if states[int(i)].tobytes() not in used)
  black=states[chosen];assert not black.all()
  used.add(black.tobytes());name=f'coverage_{int(target*100)}_path{source}'
  contexts.append({'name':name,'black':black.copy(),'path':actions[:path_lengths[chosen]]})
  report.append({'name':name,'requested_coverage':target,'actual_coverage':float(cover[chosen]),
    'controlled':int(black.sum()),'actions':int(path_lengths[chosen]),'trajectory_source':source})
 assert len(contexts)==5
 return contexts,{'background_construction_calls':sum(len(x[2]) for x in histories),
  'contexts':[{'name':c['name'],'controlled':int(c['black'].sum()),'path':c['path']} for c in contexts],
  'coverage_selection':report,'all_states_reachable':True,'source_uses_biomarker_labels':False}

class CoverageRanker(previous.MultiScaleRanker):
 def teacher_losses(self,score):
  within,_=super().teacher_losses(score)
  temperature=CONFIG['teacher_temperature']
  ref=F.log_softmax(self.base/temperature,0);current=F.log_softmax(score/temperature,0)
  global_kl=(ref.exp()*(ref-current)).sum().clamp_min(0)*temperature**2
  return within,global_kl

class Trainer(previous.Trainer):
 def __init__(self,net):
  super().__init__(net);self.dual=CONFIG['dual_multiplier_initial']
 def update(self,examples):
  harness.CONFIG['head_teacher_weight']=self.dual
  result=super().update(examples)
  with torch.no_grad():divergence=float(self.net.teacher_losses(self.net.components()[0])[1])
  used=self.dual
  self.dual=float(np.clip(self.dual+CONFIG['dual_update_rate']*(divergence-CONFIG['global_KL_target']),0,CONFIG['dual_multiplier_max']))
  result.update({'global_reference_KL':divergence,'trust_multiplier_used':used,'next_trust_multiplier':self.dual})
  return result

references_module.make_contexts=make_contexts
harness.GlobalRanker=CoverageRanker
harness.Trainer=Trainer
old_build=harness.build
def build(graph,seed):
 harness.CONFIG['head_teacher_weight']=CONFIG['dual_multiplier_initial']
 return old_build(graph,seed)
harness.build=build

old_check=harness.check
def check(graph,out):
 old_check(graph,out)
 proposer,net,background,provenance,refs=harness.build(graph,2026)
 levels=[float(c['black'].mean()) for c in net.contexts]
 assert max(levels)>.5,levels
 examples,record=harness.matched_search(proposer,net,2026,1)
 total=equal=variable=0
 for c in record['contexts']:
  for root in c['results']:
   values=[v['delta'] for v in root['cases']];total+=1
   equal+=int(all(v==root['gain1'] for v in values));variable+=int(len(set(values))>1)
 # An outside candidate competes in the full normalization, unlike head-only KL.
 with torch.no_grad():
  base=net.base.clone();outside=int(torch.argmin(base));perturbed=base.clone();perturbed[outside]=base.max()+20
  assert float(net.teacher_losses(perturbed)[1])>float(net.teacher_losses(base)[1])+1
 result=json.loads((out/'preflight_checks.json').read_text())
 result.update({'coverage_levels':levels,'coverage_selection':background['coverage_selection'],
  'global_KL_detects_outside_score_intrusion':True,'equal_to_immediate_fraction':equal/total,
  'continuation_dependent_fraction':variable/total,'candidates':total})
 write_json(out/'preflight_checks.json',result)
 print(json.dumps({'phase':'coverage_check','passed':True,'coverage':levels,
  'equal_to_immediate_fraction':equal/total,'continuation_dependent_fraction':variable/total}),flush=True)

old_evaluate=previous.old_evaluate
def evaluate(data,scores,out):
 old_evaluate(data,scores,out)
 for file in ['metrics_per_seed.csv','curves_per_seed.csv','metrics_mean_sd.csv','type_composition.csv',
              'comparison_to_paper_estimates.csv','mean_precision_Top500_1000.csv']:
  p=out/file;frame=pd.read_csv(p)
  if 'method' in frame:frame['method']=frame.method.replace({'V5':'V8'})
  frame.to_csv(p,index=False,encoding='utf-8-sig')
 p=out/'paired_hit_changes.csv';frame=pd.read_csv(p).rename(columns={'V5':'V8'});frame.to_csv(p,index=False,encoding='utf-8-sig')

harness.check=check;harness.evaluate_all=evaluate
if __name__=='__main__':harness.main()
