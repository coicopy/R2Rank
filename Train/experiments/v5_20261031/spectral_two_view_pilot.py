"""Two-view control/spectral candidates; weights fixed at one half each."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.runtime import np,pd,write_json,TYPES
from rna_controlrank.data import Data
OUT=ROOT/'results/v63_20261031_spectral_two_view';OUT.mkdir(exist_ok=False)
data=Data('cpu');n=data.nodes;ids=np.arange(n)
f=pd.read_csv(ROOT/'results/v5_20261031_five_model_ensemble/V5_TC_mean_percentile_ranking.csv').sort_values('compact_id')
model=f.score.to_numpy()
with np.load(ROOT/'results/v62_20261031_graph_view_candidates/structural_components.npz') as z:
 spectral=z['spectral'].copy();degree=z['degree'].copy()
def rank(v):
 order=np.lexsort((np.arange(len(v)),-v));r=np.empty(len(v));r[order]=np.linspace(1,0,len(v));return r
ref_order=np.lexsort((ids,-model));slots=np.empty(n,dtype=int);slots[ref_order]=np.arange(n)
m=ids[data.true_types==2];orders={};components={}
views={'control_spectral_equal':spectral,'control_degree_normalized_spectral_equal':spectral/np.sqrt(np.maximum(1,degree))}
for name,view in views.items():
 value=.5*rank(model[m])+.5*rank(view[m]);order=m[np.lexsort((m,-value))]
 assigned=slots.copy();assigned[order]=np.sort(slots[m]);orders[name]=np.argsort(assigned);components[name]=value
write_json(OUT/'protocol.json',{'candidates':list(views),'weights':[.5,.5],
 'spectral':'principal eigenvector of the frozen full undirected adjacency',
 'normalized_variant':'divide principal-eigenvector magnitude by sqrt degree before within-type ranking',
 'scope':'mRNA identities only; other RNA types and all type prefix counts unchanged',
 'new_training':False,'new_expression':False,'labels_in_scoring':False,
 'motivation':'earlier spectral three-view improved overall tail but mRNA tail still lagged; evaluate a simpler two-view architecture',
 'status':'exploratory method selection; all candidates retained'})
np.savez(OUT/'components.npz',**components)
from rna_controlrank.evaluation import load_labels
y=load_labels(data);rows=[]
for name,order in orders.items():
 table=data.mapping.iloc[order].copy();table.insert(0,'rank',np.arange(1,n+1));table['known_label_evaluation_only']=y[order]
 table.to_csv(OUT/(name+'_ranking.csv'),index=False,encoding='utf-8-sig')
 for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
  subset=order if scope=='all' else order[data.true_types[order]==TYPES.index(scope)]
  denom=941 if scope=='all' else int(y[data.true_types==TYPES.index(scope)].sum())
  for k,h in enumerate(np.cumsum(y[subset[:cap]]),1):rows.append({'method':name,'scope':scope,'top_k':k,'hits':int(h),'precision':h/k,'recall':h/denom,'f1':2*h/(k+denom)})
df=pd.DataFrame(rows);df.to_csv(OUT/'curves.csv',index=False,encoding='utf-8-sig')
summary=df[((df.scope=='all')&df.top_k.isin([100,500,900,1000]))|((df.scope=='mrna')&df.top_k.isin([200,500,700]))]
summary.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');print(summary.pivot(index='method',columns=['scope','top_k'],values='hits').to_string())
