"""Finite, predeclared graph-view pilot family. No label-fitted weights."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.runtime import np,pd,sp,write_json,TYPES
from rna_controlrank.data import Data
import networkx as nx
from scipy.sparse.linalg import eigsh
OUT=ROOT/'results/v62_20261031_graph_view_candidates';OUT.mkdir(exist_ok=False)
data=Data('cpu');n=data.nodes;ids=np.arange(n);a=sp.csr_matrix(data.adjacency.astype(float))
source=ROOT/'results/v5_20261031_five_model_ensemble/V5_TC_mean_percentile_ranking.csv'
table=pd.read_csv(source).sort_values('compact_id');model=table.score.to_numpy()
with np.load(ROOT/'results/v6_20261031_structural_diffusion_pilot/components.npz') as z:pr=z['pagerank'].copy();full_ppr=z['personalized_diffusion'].copy()
def rank(v):
 order=np.lexsort((np.arange(len(v)),-v));r=np.empty(len(v));r[order]=np.linspace(1,0,len(v));return r
def stochastic(matrix):
 matrix=matrix.tocsr();degree=np.asarray(matrix.sum(1)).ravel()
 valid=degree>0;inverse=np.divide(1.,degree,out=np.zeros_like(degree),where=valid)
 p=sp.diags(inverse)@matrix
 if matrix.shape[0]==matrix.shape[1]:p=p+sp.diags((~valid).astype(float))
 return p.tocsr()
def diffuse(p,prior,restart):
 prior=prior/prior.sum();v=prior.copy()
 for _ in range(2000):
  w=restart*prior+(1-restart)*(p.T@v)
  if abs(v-w).sum()<1e-12:return w
  v=w
 raise RuntimeError('No convergence')
m=ids[data.true_types==2];mi=ids[data.true_types==1];lnc=ids[data.true_types==0]
direct=stochastic(a[m][:,m])
def metapath(bridge):
 left=a[m][:,bridge];right=a[bridge][:,m]
 p=stochastic(left)@stochastic(right)
 row=np.asarray(p.sum(1)).ravel();p=p+sp.diags((row==0).astype(float))
 return stochastic(p)
meta=(direct+metapath(mi)+metapath(lnc))/3
local_seed=rank(model[m])**4+1e-12
direct_pr=diffuse(direct,np.ones(len(m)),.15);direct_ppr=diffuse(direct,local_seed,.3)
meta_pr=diffuse(meta,np.ones(len(m)),.15);meta_ppr=diffuse(meta,local_seed,.3)
degree=np.asarray(a.sum(1)).ravel()
core_dict=nx.core_number(nx.from_scipy_sparse_array(a));core=np.array([core_dict[i] for i in ids])
_,evec=eigsh(a,k=1,which='LA',v0=np.ones(n));spectral=np.abs(evec[:,0])
views={
 'degree_diffusion':(degree[m],full_ppr[m]),
 'core_diffusion':(core[m],full_ppr[m]),
 'spectral_diffusion':(spectral[m],full_ppr[m]),
 'mrna_direct_diffusion':(direct_pr,direct_ppr),
 'mrna_metapath_diffusion':(meta_pr,meta_ppr),
}
write_json(OUT/'protocol.json',{'family':list(views),'model_weight':.5,'structural_weights':[.25,.25],
 'mRNA_only':True,'lncRNA_miRNA_orders_unchanged':True,'global_type_slots':'V5_TC equal five-model rank ensemble',
 'no_label_fitted_weights':True,'all_candidates_reported':True,'new_training':False,
 'metapaths':['mRNA-mRNA','mRNA-miRNA-mRNA','mRNA-lncRNA-mRNA'],
 'interpretation':'additional shared-neighbor walks, not proof of causal regulation',
 'zero_degree_rule':'self loop in square transitions; missing projected paths retain own state',
 'primary_hypothesis':'mRNA-specific topology may complement control-derived ordering',
 'analysis_status':'exploratory candidates designed after prior graph-branch results'})
base_order=np.lexsort((ids,-model));slots=np.empty(n,dtype=int);slots[base_order]=np.arange(n)
orders={};component_data={'model':model,'degree':degree,'core':core,'spectral':spectral}
for name,(v1,v2) in views.items():
 score=.5*rank(model[m])+.25*rank(v1)+.25*rank(v2)
 learned=m[np.lexsort((m,-score))];final_slots=slots.copy();final_slots[learned]=np.sort(slots[m])
 orders[name]=np.argsort(final_slots);component_data[name+'_local_score']=score
np.savez(OUT/'structural_components.npz',**component_data)
from rna_controlrank.evaluation import load_labels
labels=load_labels(data);rows=[];curves=[]
for name,order in orders.items():
 f=data.mapping.iloc[order].copy();f.insert(0,'rank',np.arange(1,n+1));f['known_label_evaluation_only']=labels[order]
 f.to_csv(OUT/(name+'_ranking.csv'),index=False,encoding='utf-8-sig')
 for scope,cap in [('all',1000),('mrna',700)]:
  subset=order if scope=='all' else order[data.true_types[order]==2];denom=941 if scope=='all' else 757
  for k,h in enumerate(np.cumsum(labels[subset[:cap]]),1):
   r={'method':name,'scope':scope,'top_k':k,'hits':int(h),'precision':h/k,'recall':h/denom,'f1':2*h/(k+denom)}
   curves.append(r)
   if (scope=='all' and k in [100,500,900,1000]) or (scope=='mrna' and k in [200,500,700]):rows.append(r)
pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(curves).to_csv(OUT/'curves.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(rows).pivot(index='method',columns=['scope','top_k'],values='hits').to_string())
