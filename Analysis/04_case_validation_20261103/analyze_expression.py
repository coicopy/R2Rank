from pathlib import Path
import torch
import pandas as pd
import numpy as np
import csv,gzip,io,json,hashlib,re
from scipy import stats

W=Path(__file__).resolve().parent
for name in ['results','inputs','figures','documents']:(W/name).mkdir(exist_ok=True)
RPATH=W/'inputs/snapshots/R2Rank_full_ranking.csv'
r=pd.read_csv(RPATH).sort_values('rank'); r['type_rank']=r.groupby('rna_type').cumcount()+1
mir=r[r.rna_type.eq('mirna')].copy(); top=mir.head(10)
protocol={'date':'2026-11-03','ranking_sha256':hashlib.sha256(RPATH.read_bytes()).hexdigest(),
 'model':'Fixed R2Rank V20; no retraining or score changes',
 'primary_candidates':top.rna_name.tolist(),'primary_case':'hsa-miR-628-3p (miRNA rank 1)',
 'secondary_preidentified_cases':['hsa-miR-142-3p','hsa-miR-335-5p'],
 'serum':['GSE59856: PC vs healthy, define expression direction','GSE85589: PC vs healthy, apply GSE59856 direction without flipping'],
 'normalization':'Use submitter processed log-scale values; no re-log, cross-platform pooling, or disease-driven probe selection',
 'mirna_test':'Two-sided Mann-Whitney U; BH over fixed top 10 per cohort; full network miRNA tests separately BH corrected',
 'auc':'Stratified percentile bootstrap 2000 replicates, RNG 20261103; direction from GSE59856 median difference, mean difference breaks exact-zero median ties; no classification model fitting; omit missing samples per RNA',
 'replication':'Same direction, BH q<0.05 in both cohorts; AUC is single-RNA discrimination, not R2Rank model AUC',
 'specificity':'GSE59856 PC vs benign pancreatic/biliary disease, and PC vs other cancers; use healthy-reference direction, no retraining',
 'mrna_primary':r[r.rna_type.eq('mrna')].head(10).rna_name.tolist(),
 'mrna_preidentified_context':['BPTF','HSPA1B','RMND5A','MET','KRAS','ANXA2','YAP1','LPCAT4','PLA2G10','CXCR2','CXCR1','HK3'],
 'mrna_test':'GSE62452 tumor-adjacent matched pairs; unique-symbol probes only, median across probes; two-sided Wilcoxon, BH across all fixed available primary+context genes',
 'network':'Adjacency edges denote original network associations, not independently verified targeting',
 'survival':'Not a primary endpoint; no event coding inferred without source verification',
 'interpretation':'External case validation and mechanistic support, not causal validation of the algorithm; literature may overlap historical known-list sources'}
(W/'inputs/analysis_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
top.to_csv(W/'inputs/fixed_top10_miRNA.csv',index=False)

def parse_geo(acc):
 meta={};table=[];active=False
 with gzip.open(W/'raw'/f'{acc}_series_matrix.txt.gz','rt',encoding='utf-8') as f:
  for line in f:
   if line.startswith('!series_matrix_table_end'):break
   if active:table.append(line);continue
   if line.startswith('!series_matrix_table_begin'):active=True;continue
   if line.startswith('!Sample_'):
    vals=next(csv.reader([line],delimiter='\t'));key=vals[0][8:];k=key;i=1
    while k in meta:i+=1;k=key+'_'+str(i)
    meta[k]=vals[1:]
 matrix=pd.read_csv(io.StringIO(''.join(table)),sep='\t',index_col=0);matrix.index=matrix.index.astype(str)
 m=pd.DataFrame(meta).set_index('geo_accession');m=m.loc[matrix.columns]
 for c in list(m.columns):
  if c.startswith('characteristics_ch1'):
   v=m[c].str.split(': ',n=1,expand=True)
   if v.shape[1]>1 and v[0].nunique()==1:m[v.iloc[0,0]]=v[1]
 m.to_csv(W/'results'/f'{acc}_sample_metadata.csv')
 return matrix,m

def bh(p):
 p=np.array(p,float);order=np.argsort(p);v=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];a=np.empty_like(v);a[order]=np.minimum(v,1);return a
def auc(x,y):
 z=np.r_[x,y];return (stats.rankdata(z)[:len(x)].sum()-len(x)*(len(x)+1)/2)/(len(x)*len(y))
def auc_ci(x,y,rng):
 xx=rng.choice(x,(2000,len(x))); yy=rng.choice(y,(2000,len(y)))
 ranks=stats.rankdata(np.concatenate([xx,yy],axis=1),axis=1)
 bs=(ranks[:,:len(x)].sum(axis=1)-len(x)*(len(x)+1)/2)/(len(x)*len(y))
 return np.quantile(bs,[.025,.975])

ann=pd.read_csv(W/'raw/GPL18941_annotation.tsv',sep='\t',dtype=str)
name_to_id=dict(zip(ann.miRNA_ID_LIST,ann.ID))
ann2=pd.read_csv(W/'raw/GPL19117_annotation.tsv',sep='\t',dtype=str)
for _,a in ann2.iterrows():
 name=str(a['Transcript ID(Array Design)']);acc=str(a['Accession'])
 if name.startswith('hsa-') and acc.startswith('MIMAT') and name not in name_to_id:name_to_id[name]=acc
mir['MIMAT']=mir.rna_name.map(name_to_id);mir.to_csv(W/'results/miRNA_identifier_mapping.csv',index=False)
sets={a:parse_geo(a) for a in ['GSE59856','GSE85589','GSE62452']}
directions={};rows=[];long=[];rng=np.random.default_rng(20261103);sizes=[]
for acc in ['GSE59856','GSE85589']:
 x,m=sets[acc];x.index=x.index.str.replace('_st','',regex=False)
 if acc=='GSE59856':
  group=m['disease state'];case=group.eq('pancreatic cancer');control=group.eq('healthy control')
 else:
  group=m['source_name_ch1'];case=group.eq('serum miRNA (pancreatic cancer)');control=group.eq('serum miRNA (healthy control)')
 sizes.append({'dataset':acc,'all_samples':len(m),'cases':int(case.sum()),'healthy_controls':int(control.sum()),'matrix_rows':len(x),'platform':m.platform_id.iloc[0]})
 for _,rr in mir.iterrows():
  name=rr.rna_name;mid=rr.MIMAT
  if pd.isna(mid) or mid not in x.index:continue
  values=x.loc[mid];v=values[case].dropna().to_numpy(float);c=values[control].dropna().to_numpy(float);delta=float(np.median(v)-np.median(c))
  if acc=='GSE59856':directions[name]=1 if (delta if delta!=0 else np.mean(v)-np.mean(c))>=0 else -1
  if name not in directions:continue
  s=directions[name];score=auc(s*v,s*c);p=stats.mannwhitneyu(v,c,alternative='two-sided',method='asymptotic').pvalue
  low,high=auc_ci(s*v,s*c,rng) if rr.type_rank<=10 else (np.nan,np.nan)
  mean_delta=float(np.mean(v)-np.mean(c)); pooled=pd.Series(np.r_[v,c]);modal_frac=float(pooled.value_counts().iloc[0]/len(pooled))
  rows.append({'dataset':acc,'rna':name,'MIMAT':mid,'overall_rank':rr['rank'],'type_rank':rr.type_rank,'n_case':len(v),'n_control':len(c),'median_case':np.median(v),'median_control':np.median(c),'median_difference_log2':delta,'mean_difference_log2':mean_delta,'modal_value_fraction':modal_frac,'direction_reference':s,'direction_consistent':bool((delta if delta!=0 else mean_delta)*s>0),'p':p,'auc_fixed_direction':score,'auc_ci_low':low,'auc_ci_high':high})
  if rr.type_rank<=10:
   for sid,val in values.items():long.append({'dataset':acc,'sample':sid,'rna':name,'expression':val,'group':'Pancreatic cancer' if case[sid] else ('Healthy control' if control[sid] else str(group[sid]))})
out=pd.DataFrame(rows);out['q_network']=out.groupby('dataset').p.transform(lambda z:bh(z.values));out['q_top10']=np.nan
for acc in ['GSE59856','GSE85589']:
 idx=out.index[(out.dataset==acc)&(out.type_rank<=10)];out.loc[idx,'q_top10']=bh(out.loc[idx,'p'])
out.to_csv(W/'results/miRNA_all_network_external_validation.csv',index=False)
out[out.type_rank<=10].to_csv(W/'results/miRNA_top10_external_validation.csv',index=False)
pd.DataFrame(long).to_csv(W/'results/miRNA_top10_expression_long.csv',index=False)
pd.DataFrame(sizes).to_csv(W/'results/cohort_summary.csv',index=False)

# Independent specificity comparisons: the same disease direction is retained.
spec=[];x,m=sets['GSE59856'];g=m['disease state'];case=g.eq('pancreatic cancer')
for label,mask in [('Benign pancreatic/biliary',g.eq('benign pancreatic or biliary tract diseases')),('Other cancers',g.str.contains('cancer')&~case)]:
 for _,rr in mir.head(10).iterrows():
  if rr.MIMAT not in x.index:continue
  v=x.loc[rr.MIMAT,case].dropna().to_numpy(float);c=x.loc[rr.MIMAT,mask].dropna().to_numpy(float);s=directions[rr.rna_name];lo,hi=auc_ci(s*v,s*c,rng)
  spec.append({'rna':rr.rna_name,'comparison':label,'n_case':len(v),'n_control':len(c),'auc_fixed_direction':auc(s*v,s*c),'ci_low':lo,'ci_high':hi,'p':stats.mannwhitneyu(v,c,method='asymptotic').pvalue})
spec=pd.DataFrame(spec);spec['q']=spec.groupby('comparison').p.transform(lambda z:bh(z.values));spec.to_csv(W/'results/miRNA_top10_specificity.csv',index=False)

# GSE62452: platform probe annotations, excluding multi-symbol probes.
x,m=sets['GSE62452'];a=pd.read_csv(W/'raw/GPL6244_annotation.tsv',sep='\t',dtype=str)
probe_rows=[]
for _,rr in a.iterrows():
 syms=sorted(set(t.split(' // ')[1] for t in str(rr.gene_assignment).split(' /// ') if len(t.split(' // '))>=2 and t.split(' // ')[1]!='---'))
 probe_rows.append({'probe':rr.ID,'symbols':';'.join(syms),'symbol':syms[0] if len(syms)==1 else '', 'n_symbols':len(syms)})
pa=pd.DataFrame(probe_rows);pa.to_csv(W/'results/GPL6244_probe_mapping_audit.csv',index=False)
good=pa[(pa.n_symbols==1)&pa.probe.isin(x.index)].set_index('probe');gx=x.loc[good.index].groupby(good.symbol).median()
gx.to_csv(W/'results/GSE62452_unique_gene_expression.csv.gz',compression='gzip')
pair_info=pd.read_csv(W/'raw/GSE62452_author_pairs.csv').set_index('GSE ID')
m['pair_id']=pair_info['Paired Sample ID'].reindex(m.index)
tum=m.tissue.eq('Pancreatic tumor');normal=m.tissue.eq('adjacent pancreatic non-tumor')
tc=m[tum].groupby('pair_id').apply(lambda z:list(z.index))
nc=m[normal].groupby('pair_id').apply(lambda z:list(z.index))
pairs=[(k,tc[k][0],nc[k][0]) for k in sorted(set(tc.index)&set(nc.index)) if len(tc[k])==1 and len(nc[k])==1]
pd.DataFrame(pairs,columns=['pair_id','tumor_sample','adjacent_sample']).to_csv(W/'results/GSE62452_matched_pairs.csv',index=False)
genes=list(dict.fromkeys(protocol['mrna_primary']+protocol['mrna_preidentified_context']))
mr=[];mlong=[]
for gene in genes:
 if gene not in gx.index:mr.append({'gene':gene,'status':'not uniquely mapped'});continue
 t=gx.loc[gene,[p[1] for p in pairs]].to_numpy(float);n=gx.loc[gene,[p[2] for p in pairs]].to_numpy(float);d=t-n
 mr.append({'gene':gene,'status':'mapped','n_pairs':len(pairs),'median_paired_difference_log2':np.median(d),'mean_paired_difference_log2':np.mean(d),'p':stats.wilcoxon(d,alternative='two-sided',method='auto').pvalue,'n_tumor':int(tum.sum()),'n_adjacent':int(normal.sum()),'n_probes':int((good.symbol==gene).sum()),'in_r2rank_network':gene in set(r.rna_name)})
 for j,(pid,ts,ns) in enumerate(pairs):
  mlong.extend([{'gene':gene,'pair':pid,'sample':ts,'group':'Tumor','expression':t[j]},{'gene':gene,'pair':pid,'sample':ns,'group':'Adjacent','expression':n[j]}])
mr=pd.DataFrame(mr);mr['q']=np.nan;idx=mr.index[mr.status=='mapped'];mr.loc[idx,'q']=bh(mr.loc[idx,'p']);mr.to_csv(W/'results/mRNA_tissue_validation.csv',index=False)
pd.DataFrame(mlong).to_csv(W/'results/mRNA_tissue_expression_long.csv',index=False)
summary={'ranking_unchanged':hashlib.sha256(RPATH.read_bytes()).hexdigest()==protocol['ranking_sha256'],'miRNA_total':len(mir),'miRNA_mapped':int(mir.MIMAT.notna().sum()),'paired_tissues':len(pairs),'top10_results':out[out.type_rank<=10].to_dict('records')}
(W/'results/analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(out[out.type_rank<=10][['dataset','rna','median_difference_log2','auc_fixed_direction','auc_ci_low','auc_ci_high','q_top10']].to_string(index=False))
print(mr[['gene','status','median_paired_difference_log2','q']].to_string(index=False));print('Matched pairs:',len(pairs))
