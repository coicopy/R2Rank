"""Fixed label-free mRNA graph branch; all scores formed before labels load."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.runtime import np,pd,sp,write_json,TYPES
from rna_controlrank.data import Data

TYPED='--typed' in sys.argv
OUT=ROOT/('results/v61_20261031_typed_diffusion_pilot' if TYPED else 'results/v6_20261031_structural_diffusion_pilot');OUT.mkdir(exist_ok=False)
SOURCE=ROOT/'results/v5_20261031_five_model_ensemble'
data=Data('cpu');n=data.nodes;ids=np.arange(n)
table=pd.read_csv(SOURCE/'V5_TC_mean_percentile_ranking.csv').sort_values('compact_id')
model=table.score.to_numpy()
def rank(v):
 order=np.lexsort((np.arange(len(v)),-v));result=np.empty(len(v));result[order]=np.linspace(1,0,len(v));return result
def diffuse(seed,restart,typed=False):
 a=sp.csr_matrix(data.adjacency.astype(float));degree=np.asarray(a.sum(1)).ravel()
 if typed:
  rows,cols=a.nonzero();counts=np.column_stack([np.asarray(a[:,data.true_types==t].sum(1)).ravel() for t in range(3)])
  active=(counts>0).sum(1)
  weights=1/(counts[rows,data.true_types[cols]]*active[rows])
  transition=sp.csr_matrix((weights,(rows,cols)),shape=(n,n))
  np.testing.assert_allclose(np.asarray(transition.sum(1)).ravel(),1.,atol=1e-12)
 else:transition=sp.diags(1/degree)@a
 p=seed/seed.sum();x=p.copy()
 for step in range(1000):
  y=restart*p+(1-restart)*(transition.T@x)
  if abs(x-y).sum()<1e-12:return y,step+1
  x=y
 raise RuntimeError('Diffusion did not converge')

prior=np.zeros(n)
for t in range(3):
 pool=ids[data.true_types==t];local=rank(model[pool])**4+1e-12
 prior[pool]=local/local.sum()/3
pr,pr_steps=diffuse(np.ones(n),.15)
ppr,ppr_steps=diffuse(prior,.3,typed=TYPED)
base_order=np.lexsort((ids,-model));slots=np.empty(n,dtype=int);slots[base_order]=np.arange(n)
final_slots=slots.copy();m=ids[data.true_types==2]
local=.5*rank(model[m])+.25*rank(pr[m])+.25*rank(ppr[m])
ordered=m[np.lexsort((m,-local))];final_slots[ordered]=np.sort(slots[m])
score=-final_slots.astype(float);order=np.argsort(final_slots)
for t in range(3):np.testing.assert_array_equal(np.cumsum(data.true_types[order]==t),np.cumsum(data.true_types[base_order]==t))
write_json(OUT/'protocol.json',{'candidate':'V6 structural mRNA branch pilot',
 'typed_transition':TYPED,'typed_rule':'each source splits its outgoing mass equally across nonempty target RNA types; then uniformly among neighbors of that target type' if TYPED else None,
 'model_weight':.5,'PageRank_weight':.25,'model_seeded_diffusion_weight':.25,
 'PageRank_restart':.15,'seeded_restart':.3,'seed_percentile_power':4,
 'seed_type_mass':'each type gets 1/3 only for diffusion personalization, not global rank type counts',
 'scope':'mRNA within-type ranking; lncRNA/miRNA identity and order unchanged',
 'global_type_slots':'V5_TC five-model equal percentile ensemble',
 'labels_used_in_scoring':False,'new_training':False,'new_expression':False,
 'why_mRNA':'mRNA had the largest documented deficit before this pilot',
 'rule_status':'one fixed equal two-view structural branch, not per-seed tuning',
 'steps':{'pr':pr_steps,'ppr':ppr_steps},'interpretation':'graph prior probe, not a newly trained encoder'})
np.savez(OUT/'components.npz',score=score,model=model,pagerank=pr,personalized_diffusion=ppr,mrna_local_score=local)
from rna_controlrank.evaluation import load_labels
y=load_labels(data)
ranking=data.mapping.iloc[order].copy();ranking.insert(0,'rank',np.arange(1,n+1));ranking['score']=score[order];ranking['known_label_evaluation_only']=y[order]
ranking.to_csv(OUT/'rna_ranking.csv',index=False,encoding='utf-8-sig')
rows=[]
for method,ranking_ids in [('V6_graph_branch',order),('V5_TC_ensemble',base_order)]:
 for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
  subset=ranking_ids if scope=='all' else ranking_ids[data.true_types[ranking_ids]==TYPES.index(scope)]
  denom=941 if scope=='all' else int(y[data.true_types==TYPES.index(scope)].sum())
  for k,h in enumerate(np.cumsum(y[subset[:cap]]),1):
   rows.append({'method':method,'scope':scope,'top_k':k,'hits':int(h),'precision':h/k,'recall':h/denom,'f1':2*h/(k+denom)})
df=pd.DataFrame(rows);df.to_csv(OUT/'curves.csv',index=False,encoding='utf-8-sig')
summary=df[((df.scope=='all')&df.top_k.isin([100,500,900,1000]))|((df.scope=='mrna')&(df.top_k==700))]
summary.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');print(summary.to_string(index=False))
