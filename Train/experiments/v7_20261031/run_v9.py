"""Uniform-node-null calibrated reference for the unified trainable ranker.

q(i|t) is interpreted relative to a uniform choice inside its type:
score_ref(i) = log q(i|t) + log n_t - log N.
All types use the same rule; no biomarker prevalence, TopK or post-hoc slots.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_v7 as previous
from run_v7 import harness,np,pd,torch,F,write_json,sha,TYPES

CONFIG={**harness.CONFIG,'version':'V9 uniform-node-null calibrated unified ranker',
 'reference_semantics':'preference relative to within-type uniform baseline; not calibrated disease probability',
 'reference_formula':'q(i|t)*n_type/N; equivalently log q(i|t)+log n_type-log N',
 'type_prior_source':'node counts in the frozen graph, not known-positive counts',
 'type_mass_after_training':'free via learned type offsets and learned corrections',
 'initial_uniform_policy_property':'all nodes tie even when type sizes differ',
 'model_difference_from_V7':'reference decoder/teacher null normalization only; it affects training and candidate proposals',
 'posthoc_rerank':False,'manual_type_weights':False,'TopK_specific_rules':False,
 'implementation_sources':{'v9':sha(__file__),'v7':sha(previous.__file__),'harness':sha(harness.__file__)},
 'assumption':'a uniform-node null is a reasonable neutral reference; this does not imply equal disease prevalence',
}
harness.CONFIG.clear();harness.CONFIG.update(CONFIG)

class NullCalibratedRanker(previous.MultiScaleRanker):
 def __init__(self,legacy):
  probability=legacy.reference_probability.detach().clone()
  for _,ids in legacy.graph.ids.items():probability[ids]*=3*len(ids)/legacy.graph.data.nodes
  probability/=probability.sum()
  with torch.no_grad():
   legacy.reference_probability.copy_(probability)
   legacy.base.copy_(probability.log().float())
  super().__init__(legacy)

old_check=harness.check
def check(graph,out):
 sizes=np.array([len(graph.ids[t]) for t in TYPES]);N=int(sizes.sum())
 old_node_scores=(1/sizes)/3
 corrected_node_scores=(1/sizes)*(sizes/N)
 np.testing.assert_allclose(corrected_node_scores,np.full(3,1/N),atol=1e-15)
 old_check(graph,out)
 proposer,net,background,provenance,refs=harness.build(graph,2026)
 masses=[float(net.reference_probability[graph.ids[t]].sum()) for t in TYPES]
 np.testing.assert_allclose(masses,sizes/N,atol=1e-10)
 report=json.loads((out/'preflight_checks.json').read_text())
 report.update({'uniform_node_null_passed':True,'sizes':dict(zip(TYPES,sizes.tolist())),
  'old_uniform_per_node_scores':dict(zip(TYPES,old_node_scores.tolist())),
  'corrected_uniform_per_node_scores':dict(zip(TYPES,corrected_node_scores.tolist())),
  'initial_reference_type_mass':dict(zip(TYPES,masses)),
  'source_of_calibration':'network node counts only','known_positive_counts_used':False})
 write_json(out/'preflight_checks.json',report)
 print(json.dumps({'phase':'null_calibration_check','passed':True,'old_per_node_scores':old_node_scores.tolist(),
   'new_per_node_scores':corrected_node_scores.tolist(),'initial_type_mass':masses}),flush=True)

old_evaluate=previous.old_evaluate
def evaluate(data,scores,out):
 old_evaluate(data,scores,out)
 for file in ['metrics_per_seed.csv','curves_per_seed.csv','metrics_mean_sd.csv','type_composition.csv',
              'comparison_to_paper_estimates.csv','mean_precision_Top500_1000.csv']:
  p=out/file;frame=pd.read_csv(p)
  if 'method' in frame:frame['method']=frame.method.replace({'V5':'V9'})
  frame.to_csv(p,index=False,encoding='utf-8-sig')
 p=out/'paired_hit_changes.csv';frame=pd.read_csv(p).rename(columns={'V5':'V9'});frame.to_csv(p,index=False,encoding='utf-8-sig')

harness.GlobalRanker=NullCalibratedRanker;harness.check=check;harness.evaluate_all=evaluate
if __name__=='__main__':harness.main()
