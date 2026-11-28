from pathlib import Path
import torch
import numpy as np,pandas as pd
from scipy import stats
import json
W=Path(__file__).resolve().parent;O=W/'results';rng=np.random.default_rng(20261104)
def bh(p):
 p=np.array(p);o=np.argsort(p);q=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];a=np.empty_like(q);a[o]=np.minimum(q,1);return a
x=pd.read_csv(O/'miRNA_top10_expression_long.csv');rows=[];dem=[]
for acc in ['GSE59856','GSE85589']:
 m=pd.read_csv(O/f'{acc}_sample_metadata.csv',index_col=0);m['age_numeric']=pd.to_numeric(m.age,errors='coerce');m['male']=m.gender.str.lower().map({'male':1,'female':0,'m':1,'f':0})
 for group in ['Pancreatic cancer','Healthy control']:
  ids=x[(x.dataset==acc)&(x.group==group)].sample if False else x.loc[(x.dataset==acc)&(x.group==group),'sample'].unique();d=m.loc[ids]
  dem.append({'dataset':acc,'group':group,'n':len(d),'age_available':int(d.age_numeric.notna().sum()),'age_median':d.age_numeric.median(),'age_Q1':d.age_numeric.quantile(.25),'age_Q3':d.age_numeric.quantile(.75),'male':d.male.sum(),'sex_available':d.male.notna().sum()})
 for name,df in x[(x.dataset==acc)&x.group.isin(['Pancreatic cancer','Healthy control'])].groupby('rna'):
  df=df.set_index('sample').join(m[['age_numeric','male']]).dropna(subset=['expression','age_numeric','male']);y=df.expression.to_numpy();design=np.c_[np.ones(len(df)),df.group.eq('Pancreatic cancer').astype(float),df.age_numeric,df.male]
  if np.linalg.matrix_rank(design)<4:continue
  inv=np.linalg.inv(design.T@design);beta=inv@design.T@y;res=y-design@beta;h=np.sum((design@inv)*design,axis=1);u=res/(1-h);cov=inv@(design.T@(u[:,None]**2*design))@inv;se=np.sqrt(cov[1,1]);p=2*stats.norm.sf(abs(beta[1]/se))
  rows.append({'dataset':acc,'rna':name,'n_complete':len(df),'n_case':int(df.group.eq('Pancreatic cancer').sum()),'n_control':int(df.group.eq('Healthy control').sum()),'adjusted_case_coefficient':beta[1],'HC3_se':se,'ci_low':beta[1]-1.96*se,'ci_high':beta[1]+1.96*se,'p':p})
out=pd.DataFrame(rows);out['q_top10']=out.groupby('dataset').p.transform(lambda v:bh(v.values));out.to_csv(O/'miRNA_age_sex_adjusted_sensitivity.csv',index=False);pd.DataFrame(dem).to_csv(O/'serum_cohort_demographics.csv',index=False)
m=pd.read_csv(O/'mRNA_tissue_expression_long.csv');mr=pd.read_csv(O/'mRNA_tissue_validation.csv');boot=[]
for gene,df in m.groupby('gene'):
 p=df.pivot(index='pair',columns='group',values='expression');d=(p.Tumor-p.Adjacent).to_numpy();b=np.median(rng.choice(d,(5000,len(d))),axis=1);lo,hi=np.quantile(b,[.025,.975]);boot.append({'gene':gene,'paired_median_ci_low':lo,'paired_median_ci_high':hi,'up_pairs':int((d>0).sum()),'down_pairs':int((d<0).sum())})
mr=mr.drop(columns=['paired_median_ci_low','paired_median_ci_high','up_pairs','down_pairs'],errors='ignore').merge(pd.DataFrame(boot),on='gene',how='left');mr.to_csv(O/'mRNA_tissue_validation.csv',index=False)
v=pd.read_csv(O/'miRNA_top10_external_validation.csv');ref=v[v.dataset=='GSE59856'].set_index('rna');rep=v[v.dataset=='GSE85589'].set_index('rna');names=ref.index
s={'top10_miRNA_available_both':len(set(names)&set(rep.index)),'GSE59856_q05':int((ref.q_top10<.05).sum()),'GSE85589_q05':int((rep.q_top10<.05).sum()),'both_q05_same_direction':int(((ref.q_top10<.05)&(rep.q_top10<.05)&rep.direction_consistent).sum()),'GSE59856_modal_fraction_ge_90pct':int((ref.modal_value_fraction>=.9).sum()),'GSE62452_author_matched_pairs':60,'GSE62452_fixed_top10_unambiguous':int(mr.head(10).status.eq('mapped').sum()),'GSE62452_fixed_top10_q05':int((mr.head(10).q<.05).sum()),'analysis_type':'external retrospective validation of fixed candidates; no model changes'}
(O/'publication_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(json.dumps(s,indent=2));print(out[out.rna=='hsa-miR-335-5p'].to_string(index=False));print(pd.DataFrame(dem).to_string(index=False))
