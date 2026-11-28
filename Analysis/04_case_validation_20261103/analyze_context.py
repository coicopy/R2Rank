from pathlib import Path
import torch
import numpy as np,pandas as pd
import json,sys,hashlib,time,subprocess
from scipy.stats import hypergeom
from types import SimpleNamespace
W=Path(__file__).resolve().parent;P=W/'inputs/snapshots';O=W/'results'
r=pd.read_csv(P/'R2Rank_full_ranking.csv').sort_values('rank');r['type_rank']=r.groupby('rna_type').cumcount()+1
z=np.load(P/'network.npz');adj=z['adjacency'].astype(bool);sub=z['subgraphs'];by=r.set_index('compact_id');mir=r[r.rna_type.eq('mirna')];top=mir.head(10)
mapping=pd.read_csv(P/'functional_background_mapped.csv',dtype=str).fillna('');nodegene={int(rr.compact_id):rr.ensembl_gene_id for _,rr in mapping.iterrows() if rr.ensembl_gene_id}
symbol=dict(zip(mapping.ensembl_gene_id,mapping.approved_symbol))
bg=json.loads((P/'background.json').read_text(encoding='utf-8'))
background=[rr.ensembl_gene_id or rr.approved_symbol for _,rr in mapping.iterrows()]
queries={rr.rna_name:sorted({nodegene[int(i)] for i in np.flatnonzero(adj[int(rr.compact_id)]) if int(i) in nodegene}) for _,rr in top.iterrows()}
payload={'organism':'hsapiens','query':queries,'sources':['GO:BP','GO:MF','GO:CC','KEGG'],'background':background,'domain_scope':'custom_annotated','ordered':False,'all_results':True,'no_iea':False,'no_evidences':False,'significance_threshold_method':'fdr','user_threshold':0.05}
req=W/'raw/neighborhood_request.json';res=W/'raw/neighborhood_response.json';req.write_text(json.dumps(payload),encoding='utf-8')
if not res.exists():
 cmd="[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://biit.cs.ut.ee/gprofiler/api/gost/profile/' -Method Post -ContentType 'application/json' -InFile '"+str(req)+"' -OutFile '"+str(res)+"' -TimeoutSec 55"
 subprocess.run(['powershell','-NoProfile','-Command',cmd],check=True)
res=json.loads(res.read_text(encoding='utf-8'));assert res['meta']['version']==bg['meta']['version']
def bh(p):
 p=np.array(p);o=np.argsort(p);q=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];a=np.empty_like(q);a[o]=np.minimum(q,1);return a
edges=[];summary=[];rows=[]
for _,rr in top.iterrows():
 ids=np.flatnonzero(adj[int(rr.compact_id)]);ng={nodegene[int(i)] for i in ids if int(i) in nodegene};typed=by.loc[ids].rna_type.value_counts()
 summary.append({'rna':rr.rna_name,'type_rank':rr.type_rank,'degree':len(ids),'lncrna_neighbors':typed.get('lncrna',0),'mirna_neighbors':typed.get('mirna',0),'mrna_neighbors':typed.get('mrna',0),'unique_annotated_coding_neighbors':len(ng)})
 for i in ids:edges.append({'miRNA':rr.rna_name,'neighbor':by.loc[i,'rna_name'],'neighbor_type':by.loc[i,'rna_type'],'neighbor_overall_rank':int(by.loc[i,'rank']),'neighbor_type_rank':int(by.loc[i,'type_rank']),'edge_meaning':'input-network association; direction and direct targeting not inferred'})
 for src in ['GO:BP','GO:MF','GO:CC','KEGG']:
  tt=[t for t in bg['result'] if t['source']==src];observed=[t for t in res['result'] if t['source']==src and t['query']==rr.rna_name];seen={t['native']:t for t in observed}
  assert observed
  n=observed[0]['query_size'];N=observed[0]['effective_domain_size'];qgenes=res['meta']['genes_metadata']['query'][rr.rna_name]['ensgs']
  for t in tt:
   obs=seen.get(t['native']);k=obs['intersection_size'] if obs else 0;M=t['term_size'];p=float(hypergeom.sf(k-1,N,M,n)) if n else 1.
   hit=[g for g,e in zip(qgenes,obs['intersections']) if e] if obs else [];assert len(hit)==k
   rows.append({'rna':rr.rna_name,'source':src,'term_id':t['native'],'term_name':t['name'],'n_query':n,'N_background':N,'M_term':M,'overlap':k,'fold_enrichment':k/n/(M/N) if n else 0,'p':p,'genes':';'.join(sorted(symbol.get(g,g) for g in hit))})
out=pd.DataFrame(rows);out['q_across_top10']=out.groupby('source').p.transform(lambda x:bh(x.values));out.to_csv(O/'miRNA_network_neighborhood_all_enrichment.csv.gz',index=False,compression='gzip')
sig=out[out.q_across_top10<.05].sort_values(['q_across_top10','p']);sig.to_csv(O/'miRNA_network_neighborhood_significant.csv',index=False)
pd.DataFrame(edges).to_csv(O/'miRNA_top10_network_neighbors.csv',index=False);pd.DataFrame(summary).to_csv(O/'miRNA_top10_network_summary.csv',index=False)
print('NEIGHBORHOOD',pd.DataFrame(summary).to_string(index=False));print('SIGNIFICANT',sig.groupby(['rna','source']).size().to_string());print(sig.head(15)[['rna','source','term_name','overlap','q_across_top10']].to_string(index=False),flush=True)

# Use exactly the frozen project's simulator, including local-source propagation scope.
sys.path.insert(0,str(P));from core_source.environment import Simulator
members=[[] for _ in range(len(adj))]
for g,core in enumerate(sub):
 for local,node in enumerate(core):members[int(node)].append((g,local))
d=SimpleNamespace(nodes=len(adj),subgraphs=sub,adjacency=adj,memberships=members,device=torch.device('cpu'))
sim=Simulator(d);rng=np.random.default_rng(20261103);states=[];statemeta=[];t0=time.time()
for trial in range(5):
 black=np.zeros(len(adj),bool);steps=0
 for target in [.2,.4,.6,.8]:
  while black.mean()<target:
   node=int(rng.choice(np.flatnonzero(~black)));black,gain,_=sim.transition(black,node);steps+=1
  states.append(black.copy());statemeta.append({'state_id':len(states)-1,'trajectory':trial,'target_coverage':target,'actual_coverage':black.mean(),'active_steps':steps})
np.savez_compressed(O/'independent_control_backgrounds.npz',black=np.array(states));pd.DataFrame(statemeta).to_csv(O/'independent_control_backgrounds.csv',index=False)
gains=[]
for si,state in enumerate(states):
 for _,rr in mir.iterrows():
  node=int(rr.compact_id)
  if state[node]:continue
  nxt,gain,_=sim.transition(state,node)
  assert nxt[state].all() and int(nxt.sum()-state.sum())==gain and nxt[node]
  gains.append({'state_id':si,'trajectory':statemeta[si]['trajectory'],'coverage':statemeta[si]['actual_coverage'],'rna':rr.rna_name,'type_rank':rr.type_rank,'degree':int(adj[node].sum()),'new_controlled':gain,'forced_beyond_selected':gain-1})
g=pd.DataFrame(gains);g.to_csv(O/'all_miRNA_independent_control_gains.csv',index=False)
cs=[]
for _,rr in top.iterrows():
 v=g[g.rna==rr.rna_name];compar=[]
 for _,q in v.iterrows():
  others=g[(g.state_id==q.state_id)&(g.rna!=q.rna)].copy();others['degree_distance']=abs(np.log1p(others.degree)-np.log1p(q.degree));others=others.sort_values(['degree_distance','rna']).head(10)
  compar.append(float(q.new_controlled-others.new_controlled.mean()))
 cs.append({'rna':rr.rna_name,'type_rank':rr.type_rank,'n_legal_backgrounds':len(v),'mean_gain':v.new_controlled.mean(),'median_gain':v.new_controlled.median(),'max_gain':v.new_controlled.max(),'mean_gain_minus_10_degree_matched_miRNAs':np.mean(compar) if compar else np.nan,'fraction_with_propagation':(v.new_controlled>1).mean()})
pd.DataFrame(cs).to_csv(O/'top10_control_context_summary.csv',index=False)
(W/'inputs/context_protocol.json').write_text(json.dumps({'simulator_source':str(P/'core_source/environment.py'),'source_sha256':hashlib.sha256((P/'core_source/environment.py').read_bytes()).hexdigest(),'seed':20261103,'trajectories':5,'coverage_targets':[.2,.4,.6,.8],'comparison':'all available white network miRNAs; per-state nearest10 log-degree matched controls','scope':'computational explanation, not biological intervention','neighborhood':'one-hop original graph mRNA neighbors; not experimentally validated target sets','enrichment':'one-sided hypergeom; BH across all ten miRNA neighborhoods and all terms separately for each source','elapsed_seconds':time.time()-t0},indent=2),encoding='utf-8')
print('CONTROL',pd.DataFrame(cs).to_string(index=False),flush=True)
