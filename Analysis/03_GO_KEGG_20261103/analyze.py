from pathlib import Path
import json,csv,collections,hashlib
import torch
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
W=Path(__file__).resolve().parent;RAW=W/'raw_verified';OUT=W/'results';OUT.mkdir(exist_ok=True)
I=W/'inputs' if (W/'inputs').exists() else Path('D:/R2Rank/mechanism/02_identity_mapping_20261102')
def load(n):return json.loads((RAW/(n+'.json')).read_text(encoding='utf-8'))
bg=load('background');v=load('data_versions');sources=['GO:BP','GO:MF','GO:CC','KEGG']
mapping=pd.read_csv(I/'functional_background_mapped.csv',dtype=str).fillna('')
symbol=dict(zip(mapping.ensembl_gene_id,mapping.approved_symbol))
assert not bg['meta']['genes_metadata']['ambiguous']
assert not bg['meta']['genes_metadata']['duplicates']
assert all(r['term_size']==r['intersection_size'] for r in bg['result'])
def bh(p):
 p=np.asarray(p);order=np.argsort(p,kind='stable');q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];out=np.empty(len(p));out[order]=np.clip(q,0,1);return out
summary=[];full=[];audit=[]
for label in ['Top50','Top100','Top200']:
 d=load(label);assert d['meta']['version']==bg['meta']['version']==v['gprofiler_version']
 gm=d['meta']['genes_metadata'];assert not gm['ambiguous'] and not gm['duplicates']
 genes=gm['query']['query_1']['ensgs'];seen={r['native']:r for r in d['result']}
 for s in sources:
  terms=[r for r in bg['result'] if r['source']==s]
  observed=[r for r in d['result'] if r['source']==s]
  sizes={(r['effective_domain_size'],r['query_size']) for r in observed};assert len(sizes)==1
  N,n=next(iter(sizes));results=[];union=set()
  for t in terms:
   assert t['effective_domain_size']==N
   r=seen.get(t['native']);x=r['intersection_size'] if r else 0;M=t['term_size']
   hitgenes=[g for g,e in zip(genes,r['intersections']) if e] if r else []
   assert len(hitgenes)==x,(label,t['native'],len(hitgenes),x)
   union.update(hitgenes)
   if r:assert r['term_size']==M
   assert 0<=x<=min(n,M)<=N
   p=float(hypergeom.sf(x-1,N,M,n))
   results.append({'candidate_set':label,'source':s,'term_id':t['native'],'term_name':t['name'],'candidate_annotated_n':n,'background_annotated_N':N,'overlap_x':x,'background_term_M':M,'gene_ratio':x/n,'background_ratio':M/N,'fold_enrichment':(x/n)/(M/N),'p_raw':p,'q_gprofiler':r['p_value'] if r else 1.0,'gene_symbols':';'.join(symbol.get(g,g) for g in hitgenes),'ensembl_ids':';'.join(hitgenes)})
  assert len(union)==n,(label,s,len(union),n)
  q=bh([r['p_raw'] for r in results])
  for r,a in zip(results,q):r['q_BH']=float(a);r['significant_BH']=bool(a<.05);r['tested_terms_in_family']=len(results)
  full.extend(results)
  summary.append({'candidate_set':label,'source':s,'mapped_input':len(d['meta']['query_metadata']['queries']['query_1']),'recognized_input':len(genes),'annotated_input':n,'background_annotated':N,'tested_terms':len(results),'significant_BH':sum(r['significant_BH'] for r in results),'significant_gprofiler':sum(r['q_gprofiler']<.05 for r in results)})
  for g in genes:audit.append({'candidate_set':label,'source':s,'ensembl_id':g,'symbol':symbol.get(g,g),'annotated_in_source':g in union})
df=pd.DataFrame(full).sort_values(['candidate_set','source','q_BH','p_raw','term_id'])
df.to_csv(OUT/'all_tested_terms.csv',index=False,encoding='utf-8-sig')
df[df.significant_BH].to_csv(OUT/'significant_terms_BH.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(summary).to_csv(OUT/'analysis_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(audit).to_csv(OUT/'candidate_annotation_coverage.csv',index=False,encoding='utf-8-sig')
failed=set(bg['meta']['genes_metadata']['failed'])
mapping[mapping.ensembl_gene_id.isin(failed)].to_csv(OUT/'service_version_unmapped_genes.csv',index=False,encoding='utf-8-sig')
main=df[df.candidate_set=='Top100']
robust=[]
for _,r in main[main.significant_BH].iterrows():
 vals=df[df.term_id==r.term_id].set_index('candidate_set');robust.append({'source':r.source,'term_id':r.term_id,'term_name':r.term_name,**{f'{k}_q':float(vals.loc[k,'q_BH']) for k in ['Top50','Top100','Top200']},'significant_all_three':bool((vals.q_BH<.05).all()),'Top100_genes':r.gene_symbols})
pd.DataFrame(robust).to_csv(OUT/'main_terms_threshold_stability.csv',index=False,encoding='utf-8-sig')
protocol={'date':'2026-11-03','model':'R2Rank final V20, unchanged','primary_candidate_set':'original within-mRNA Top100, mapped then source-annotated; no backfill','sensitivity_sets':['Top50','Top200'],'background':'2353 original mRNA nodes -> 2305 unique eligible HGNC coding genes -> 2303 service-recognized genes -> source-specific annotated universe','source_versions':v,'statistics':'one-sided hypergeometric survival P(X>=x); BH separately for each candidate set and GO branch/KEGG over ALL terms with >=1 background gene, including zero-overlap terms with P=1','primary_significance':'q_BH < 0.05','api_q_retained':'q_gprofiler is supplementary, correction-family implementation can differ','ordered_query':False,'GO_IEA_included':True,'input_namespace':'HGNC Ensembl gene ID; C10orf126 approved symbol fallback for missing HGNC Ensembl ID','unmapped_service_ids':sorted(failed),'no_label_based_candidate_filtering':True,'no_model_training':True,'term_selection_for_display':'lowest primary q_BH then raw P; descriptions not used for selection','no_enrichment_proves_activation_or_causation':True}
(OUT/'analysis_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
print(pd.DataFrame(summary).to_string(index=False))
print('\nMAIN SIGNIFICANT:');print(main[main.significant_BH][['source','term_name','overlap_x','fold_enrichment','q_BH','q_gprofiler','gene_symbols']].to_string(index=False))
print('\nKEGG TOP:');print(main[main.source=='KEGG'].head(10)[['term_name','overlap_x','fold_enrichment','p_raw','q_BH','gene_symbols']].to_string(index=False))
