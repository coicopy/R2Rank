from inspect_inputs import *
from scipy import stats
from lxml import html
import hashlib
NAMES=['hsa-miR-1292-5p','hsa-miR-135a-3p','hsa-miR-128-1-5p']
ACCS=['MIMAT0005943','MIMAT0004595','MIMAT0026477']
def bh(p):
 p=np.asarray(p,float); o=np.argsort(p);a=np.empty_like(p);a[o]=np.minimum(1,np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return a
rng=np.random.default_rng(20261108)
def compare(a,b):
 a=np.array(a,float);b=np.array(b,float);a=a[np.isfinite(a)];b=b[np.isfinite(b)]
 u,p=stats.mannwhitneyu(a,b,alternative='two-sided',method='asymptotic')
 boots=rng.choice(a,(4000,len(a))).mean(1)-rng.choice(b,(4000,len(b))).mean(1)
 return dict(n_tumor=len(a),n_control=len(b),mean_difference=float(a.mean()-b.mean()),median_difference=float(np.median(a)-np.median(b)),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),p=float(p),rank_biserial=float(2*u/(len(a)*len(b))-1))
identity=[]
for name,acc in zip(NAMES,ACCS):
 t=html.fromstring((R/(acc+'.html')).read_bytes());r={'miRNA':name,'MIMAT':acc,'url':'https://www.mirbase.org/mature/'+acc}
 for tr in t.xpath('//tr'):
  cells=[' '.join(c.text_content().split()) for c in tr.xpath('./td|./th')]
  if len(cells)>1 and cells[0]=='Sequence':r['sequence']=re.search('[ACGU]{15,}',cells[1]).group()
 r['length']=len(r['sequence']);r['seed_2_8']=r['sequence'][1:8]
 r['identity_note']='Current live page and CURRENT FASTA agree. 22-nt current versus 25-nt historical sequence; seed unchanged; both lengths used for thermodynamic sensitivity.' if acc==ACCS[0] else 'Exact mature accession and current sequence confirmed.'
 r['annotation_note']='Current downloaded hairpin page: Medium confidence (prior cached result Low is superseded); not tissue-specific biogenesis proof.' if acc==ACCS[0] else 'No inference of pancreatic expression from database identity.'
 identity.append(r)
pd.DataFrame(identity).to_csv(O/'identity_audit.csv',index=False,encoding='utf-8-sig')
(O/'candidate_sequences.fasta').write_text(''.join(f">{r['miRNA']} {r['MIMAT']} current_retrieved_20261108\n{r['sequence']}\n" for r in identity)+'>hsa-miR-1292-5p historical_25nt_sensitivity\nUGGGAACGGGUUCCGGCAGACGCUG\n',encoding='utf-8')
df,md=geo(R/'GSE60978_matrix.txt.gz');ann=platform(R/'GPL15159.soft.gz')
ann['MIMAT']=ann.ACCESSION_STRING.str.extract('(MIMAT[0-9]+)');ann=ann[ann.miRNA_ID.str.startswith('hsa-')&ann.MIMAT.notna()&ann.ID.isin(df.index)]
mapped=df.loc[ann.ID].copy();mapped.index=ann.MIMAT.values;mapped=mapped.groupby(level=0).median()
case=md.index[md.tissue.eq('pancreatic ductal adenocarcinoma')];ctrl=md.index[md.tissue.eq('adjacent normal tissue')]
allp=stats.mannwhitneyu(mapped[case].values,mapped[ctrl].values,axis=1,alternative='two-sided',method='asymptotic').pvalue
allq=dict(zip(mapped.index,bh(allp)))
pd.DataFrame({'MIMAT':mapped.index,'p':allp,'q_all_mature':list(allq.values())}).to_csv(O/'GSE60978_all_mature_tests.csv',index=False)
res=[];long=[];missing=[];probe=[]
for name,acc in zip(NAMES,ACCS):
 if acc not in mapped.index:missing.append(dict(dataset='GSE60978',miRNA=name,reason='Exact mature accession absent from processed matrix/platform; other arm not substituted'));continue
 v=mapped.loc[acc];rr=compare(v[case],v[ctrl]);rr.update(dataset='GSE60978',miRNA=name,MIMAT=acc,scale='submitter RMA log2',q_all_mature=allq[acc],identity_level='platform MIMAT verified',n_probes=int((ann.MIMAT==acc).sum()));res.append(rr)
 for group,samples in [('PDAC',case),('Adjacent normal',ctrl)]:
  for s in samples:long.append(dict(dataset='GSE60978',miRNA=name,sample=s,label=md.loc[s,'title'],group=group,value=v[s]))
 for _,a in ann[ann.MIMAT==acc].iterrows():
  r=compare(df.loc[a.ID,case],df.loc[a.ID,ctrl]);r.update(miRNA=name,probe=a.ID,MIMAT=acc);probe.append(r)
 sel=ann[ann.MIMAT==acc];sel.to_csv(O/(acc+'_GPL15159_probes.csv'),index=False)
df2,m2=geo(R/'GSE41372_miRNA.txt.gz');ann2=platform(R/'GPL16142.soft.gz')
case2=m2.index[m2.tissue.eq('pancreatic ductal adenocarcinoma')];ctrl2=m2.index[m2.tissue.eq('normal pancreas')]
# NanoString processed counts are unlogged; transform for effect sizes, rank test is invariant.
log2=np.log2(df2+1)
all2=df2.loc[df2.index.str.startswith('hsa-')];p2=stats.mannwhitneyu(all2[case2].values,all2[ctrl2].values,axis=1,method='asymptotic').pvalue;q2=dict(zip(all2.index,bh(p2)))
for name,acc in zip(NAMES,ACCS):
 if name!=NAMES[0]:missing.append(dict(dataset='GSE41372',miRNA=name,reason='Exact mature arm absent; miR-135a and miR-128 are other arms'));continue
 v=log2.loc['hsa-miR-1292'];rr=compare(v[case2],v[ctrl2]);rr.update(dataset='GSE41372',miRNA=name,MIMAT=acc,scale='log2(submitter normalized count + 1)',q_all_mature=q2['hsa-miR-1292'],identity_level='historical name mapping; vendor probe sequence not public, provisional',n_probes=1);res.append(rr)
 for group,samples in [('PDAC',case2),('Normal pancreas',ctrl2)]:
  for s in samples:long.append(dict(dataset='GSE41372',miRNA=name,sample=s,label=m2.loc[s,'title'],group=group,value=v[s]))
rr=pd.DataFrame(res)
for dataset,indices in rr.groupby('dataset').groups.items():
 p=rr.loc[indices,'p'].tolist(); q=bh(p+[1.]*(3-len(p)))[:len(p)];rr.loc[indices,'q_fixed_three']=q
rr['q_all_available_tissue_tests']=bh(rr.p)
rr.to_csv(O/'tissue_candidate_tests.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(long).to_csv(O/'tissue_candidate_expression.csv',index=False)
pd.DataFrame(probe).to_csv(O/'GSE60978_probe_sensitivity.csv',index=False)
pd.DataFrame(missing).to_csv(O/'tissue_unavailable_candidates.csv',index=False)
mapped.to_pickle(O/'GSE60978_mature_expression.pkl');md.to_pickle(O/'GSE60978_metadata.pkl')
print(rr[['dataset','miRNA','n_tumor','n_control','mean_difference','p','q_fixed_three','q_all_mature']].to_string(index=False))
print('Probe sensitivity:',pd.DataFrame(probe)[['miRNA','probe','mean_difference','p']].to_dict('records'))
print('NanoString negative controls',ann2[ann2['Code Class'].str.contains('Negative',case=False)].ID.tolist())
print('NanoString candidate raw range',df2.loc['hsa-miR-1292'].min(),df2.loc['hsa-miR-1292'].max())
