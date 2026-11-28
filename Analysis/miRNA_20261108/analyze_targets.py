from inspect_inputs import *
from scipy import stats
from analyze_expression import bh,compare
# Importing analyze_expression repeats only deterministic, read-only analyses and writes task-local outputs.
s=(R/'GPL14550.platform.txt').read_text(encoding='utf-8')
ann=pd.read_csv(io.StringIO(s.split('!platform_table_begin\n')[1].split('!platform_table_end')[0]),sep='\t',dtype=str,keep_default_na=False)
df,md=geo(R/'GSE60979_matrix.txt.gz')
ann=ann[ann.ID.isin(df.index)&ann.GENE.str.fullmatch('[0-9]+')&ann.CONTROL_TYPE.eq('FALSE')]
# Some platform controls use 0 rather than FALSE; inspect the annotation values if nothing remains.
if not len(ann):
 ann=pd.read_csv(io.StringIO(s.split('!platform_table_begin\n')[1].split('!platform_table_end')[0]),sep='\t',dtype=str,keep_default_na=False)
 ann=ann[ann.ID.isin(df.index)&ann.GENE.str.fullmatch('[0-9]+')]
mat=df.loc[ann.ID].copy();mat.index=ann.GENE.values;mat=mat.groupby(level=0).median()
mir=pd.read_pickle(O/'GSE60978_mature_expression.pkl');mm=pd.read_pickle(O/'GSE60978_metadata.pkl')
md['pair_id']=md.title.str.replace(r' \[mRNA\]$','',regex=True);mm['pair_id']=mm.title.str.replace(r' \[miRNA\]$','',regex=True)
mm.index.name='geo_accession';md.index.name='geo_accession'
a=mm[mm.tissue.eq('pancreatic ductal adenocarcinoma')].reset_index()[['geo_accession','pair_id']]
b=md[md.tissue.eq('pancreatic ductal adenocarcinoma')].reset_index()[['geo_accession','pair_id']]
pairs=a.merge(b,on='pair_id',suffixes=('_miRNA','_mRNA'),validate='one_to_one');pairs.to_csv(O/'matched_PD​​AC_samples.csv'.replace('\u200b',''),index=False)
case=md.index[md.tissue.eq('pancreatic ductal adenocarcinoma')];ctrl=md.index[md.tissue.eq('adjacent normal tissue')]
targets=pd.read_csv(O/'external_predicted_targets_all.csv',dtype=str).drop_duplicates(['set','entrez'])
idmap={'MIR1292_5P':('hsa-miR-1292-5p','MIMAT0005943'),'MIR135A_3P':('hsa-miR-135a-3p','MIMAT0004595'),'MIR128_1_5P':('hsa-miR-128-1-5p','MIMAT0026477')}
neighbors=pd.read_csv(R/'miRNA_top10_network_neighbors.csv')
rows=[];cors=[];missing=[];ln=[]
for _,r in targets.iterrows():
 name,acc=idmap[r['set']];ent=r.entrez
 if ent not in mat.index:missing.append(dict(miRNA=name,gene=r.symbol,reason='Unambiguous Entrez-mapped probe absent'));continue
 rr=compare(mat.loc[ent,case],mat.loc[ent,ctrl]);rr.update(miRNA=name,gene=r.symbol,entrez=ent,n_probes=int((ann.GENE==ent).sum()),in_original_network_neighborhood=bool(((neighbors.miRNA==name)&(neighbors.neighbor==r.symbol)).any()));rows.append(rr)
 if acc not in mir.index:continue
 x=mir.loc[acc,pairs.geo_accession_miRNA].values;y=mat.loc[ent,pairs.geo_accession_mRNA].values
 rho,p=stats.spearmanr(x,y);cors.append(dict(miRNA=name,gene=r.symbol,entrez=ent,n=len(x),rho=rho,p=p,quality_note='miR-1292 probe near background; exploratory correlation cannot establish regulation' if acc=='MIMAT0005943' else 'unadjusted tumour-only Spearman; no purity covariates available'))
 for pid,v1,v2 in zip(pairs.pair_id,x,y):ln.append(dict(miRNA=name,gene=r.symbol,sample=pid,miRNA_expression=v1,mRNA_expression=v2))
res=pd.DataFrame(rows);cor=pd.DataFrame(cors)
res['q_all_target_DE']=bh(res.p);cor['q_all_target_correlations']=bh(cor.p)
for name,ix in cor.groupby('miRNA').groups.items():cor.loc[ix,'q_within_miRNA']=bh(cor.loc[ix,'p'])
res.to_csv(O/'predicted_target_tissue_DE.csv',index=False);cor.to_csv(O/'predicted_target_tumor_correlations.csv',index=False);pd.DataFrame(ln).to_csv(O/'matched_expression_long.csv',index=False);pd.DataFrame(missing).to_csv(O/'target_expression_unavailable.csv',index=False)
qc=[]
for name,acc in idmap.values():
 if acc not in mir.index:continue
 vals=mir.loc[acc];human_medians=mir.median(axis=1);human_sd=mir.std(axis=1)
 qc.append(dict(miRNA=name,median=float(vals.median()),sd=float(vals.std()),median_percentile=float(100*(human_medians<=vals.median()).mean()),sd_percentile=float(100*(human_sd<=vals.std()).mean()),min=float(vals.min()),max=float(vals.max()),neg_control_median=float(df.loc[df.index.str.startswith('(-)')].median().median()) if any(df.index.str.startswith('(-)')) else None))
# Correct control QC uses the miRNA matrix, not the mRNA platform.
dmi,_=geo(R/'GSE60978_matrix.txt.gz');neg=dmi.loc[dmi.index.str.startswith('(-)')]
for row in qc:
 row['neg_control_median']=float(neg.median().median()) if len(neg) else None
 acc=idmap[[k for k,v in idmap.items() if v[0]==row['miRNA']][0]][1]
 row['fraction_samples_below_neg_control_median']=float((mir.loc[acc]<neg.median()).mean()) if len(neg) else None
pd.DataFrame(qc).to_csv(O/'miRNA_probe_signal_QC.csv',index=False)
mat.to_pickle(O/'GSE60979_gene_expression.pkl');md.to_pickle(O/'GSE60979_metadata.pkl')
print('Matched tumour samples:',len(pairs),'targets DE:',len(res),'correlations:',len(cor))
print(cor.sort_values('p')[['miRNA','gene','rho','p','q_all_target_correlations']].head(10).to_string(index=False))
print('QC:',qc)
