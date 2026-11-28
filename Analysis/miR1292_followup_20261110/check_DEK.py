from pathlib import Path
import sys, json, io, hashlib
import numpy as np
import pandas as pd
from scipy import stats

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'miRNA_20261108'
sys.path.insert(0,str(OLD))
from inspect_inputs import geo, platform

sources=[OLD/'raw'/n for n in ['GSE60978_matrix.txt.gz','GSE60979_matrix.txt.gz','GPL15159.soft.gz','GPL14550.platform.txt']]
before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
mir,mm=geo(sources[0]); mrna,md=geo(sources[1])
ma=platform(sources[2])
ma=ma[ma.ACCESSION_STRING.str.contains('MIMAT0005943',regex=False)&ma.ID.isin(mir.index)]
assert len(ma)>0
x=mir.loc[ma.ID].median(axis=0)
txt=sources[3].read_text(encoding='utf-8')
ga=pd.read_csv(io.StringIO(txt.split('!platform_table_begin\n')[1].split('!platform_table_end')[0]),sep='\t',dtype=str,keep_default_na=False)
ga=ga[ga.GENE.eq('7913')&ga.ID.isin(mrna.index)]
assert len(ga)>0
y=mrna.loc[ga.ID].median(axis=0)
ma.to_csv(OUT/'miRNA_probe_mapping.csv',index=False,encoding='utf-8-sig')
ga.to_csv(OUT/'DEK_probe_mapping.csv',index=False,encoding='utf-8-sig')
mm['pair_id']=mm.title.str.replace(r' \[miRNA\]$','',regex=True)
md['pair_id']=md.title.str.replace(r' \[mRNA\]$','',regex=True)
a=mm.loc[mm.tissue.eq('pancreatic ductal adenocarcinoma'),['pair_id']].copy();a['miRNA_sample']=a.index
b=md.loc[md.tissue.eq('pancreatic ductal adenocarcinoma'),['pair_id']].copy();b['mRNA_sample']=b.index
pairs=a.merge(b,on='pair_id',validate='one_to_one')
pairs['miRNA_expression']=x[pairs.miRNA_sample].values;pairs['DEK_expression']=y[pairs.mRNA_sample].values
pairs=pairs.dropna(subset=['miRNA_expression','DEK_expression'])
rho,p=stats.spearmanr(pairs.miRNA_expression,pairs.DEK_expression)
case=y[md.index[md.tissue.eq('pancreatic ductal adenocarcinoma')]].dropna().values
ctrl=y[md.index[md.tissue.eq('adjacent normal tissue')]].dropna().values
u,pde=stats.mannwhitneyu(case,ctrl,alternative='two-sided',method='asymptotic')
rng=np.random.default_rng(20261110)
boot=rng.choice(case,(10000,len(case))).mean(1)-rng.choice(ctrl,(10000,len(ctrl))).mean(1)
raw=np.array([p,pde]);order=np.argsort(raw);adj=np.empty(2);adj[order]=np.minimum(1,np.maximum.accumulate(raw[order]*[2,1]))
result={'design':'exploratory literature-selected DEK bridge, not confirmatory',
 'correlation':{'n':len(pairs),'spearman_rho':float(rho),'p_two_sided':float(p),'holm_p_two_new_tests':float(adj[0]),'expected_direction':'negative'},
 'DEK_expression':{'n_PDAC':len(case),'n_normal':len(ctrl),'mean_log2_difference':float(case.mean()-ctrl.mean()),'bootstrap_95CI':np.quantile(boot,[.025,.975]).tolist(),'p_two_sided':float(pde),'holm_p_two_new_tests':float(adj[1])},
 'QC':'miRNA probe weak/near background in prior audit; correlation cannot establish regulation',
 'scope':'No survival analysis: matched individual clinical outcomes not available.'}
pairs.to_csv(OUT/'DEK_matched_samples.csv',index=False,encoding='utf-8-sig')
(OUT/'DEK_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
assert before==after
(OUT/'input_integrity.json').write_text(json.dumps({'before':before,'after':after,'unchanged':True},indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
