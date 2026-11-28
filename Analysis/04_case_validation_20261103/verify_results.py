"""Independent numeric checks; does not train or modify model rankings."""
from pathlib import Path
import torch
import numpy as np, pandas as pd
from scipy import stats
import json, hashlib, gzip, io, csv
W=Path(__file__).resolve().parent
R=W/'results'; checks=[]
def check(name, ok, detail=''):
    checks.append({'check':name,'passed':bool(ok),'detail':detail})
    if not ok: raise AssertionError(name+': '+str(detail))
protocol=json.loads((W/'inputs/analysis_protocol.json').read_text(encoding='utf-8'))
rankpath=W/'inputs/snapshots/R2Rank_full_ranking.csv'
check('Frozen ranking hash',hashlib.sha256(rankpath.read_bytes()).hexdigest()==protocol['ranking_sha256'])
v=pd.read_csv(R/'miRNA_top10_external_validation.csv')
long=pd.read_csv(R/'miRNA_top10_expression_long.csv')
check('All fixed candidates retained',len(v)==20 and v.groupby('dataset').rna.nunique().eq(10).all())
for acc,df in v.groupby('dataset'):
    q=stats.false_discovery_control(df.p.to_numpy(),method='bh')
    check(acc+' BH recomputation',np.allclose(q,df.q_top10))
for _,a in v.iterrows():
    d=long[(long.dataset==a.dataset)&(long.rna==a.rna)]
    case=d.loc[d.group=='Pancreatic cancer','expression'].dropna().to_numpy()
    control=d.loc[d.group=='Healthy control','expression'].dropna().to_numpy()
    x=case*a.direction_reference;y=control*a.direction_reference
    # Independent pairwise definition, including half-credit for exact ties.
    auc=((x[:,None]>y).sum()+.5*(x[:,None]==y).sum())/(len(x)*len(y))
    check(a.dataset+' '+a.rna+' AUC/counts',abs(auc-a.auc_fixed_direction)<1e-12 and len(x)==a.n_case and len(y)==a.n_control)
    check(a.dataset+' '+a.rna+' effect/test',np.isclose(np.median(case)-np.median(control),a.median_difference_log2) and np.isclose(stats.mannwhitneyu(case,control,method='asymptotic').pvalue,a.p))
pairs=pd.read_csv(R/'GSE62452_matched_pairs.csv')
author=pd.read_csv(W/'raw/GSE62452_author_pairs.csv').set_index('GSE ID')
check('60 distinct author-confirmed pairs',len(pairs)==60 and pairs.tumor_sample.nunique()==60 and pairs.adjacent_sample.nunique()==60 and not set(pairs.tumor_sample)&set(pairs.adjacent_sample))
for _,a in pairs.iterrows():
    check('Author pairing '+str(a.pair_id),author.loc[a.tumor_sample,'Paired Sample ID']==a.pair_id==author.loc[a.adjacent_sample,'Paired Sample ID'] and author.loc[a.tumor_sample,'T/N']=='T' and author.loc[a.adjacent_sample,'T/N']=='N')
mr=pd.read_csv(R/'mRNA_tissue_validation.csv'); ml=pd.read_csv(R/'mRNA_tissue_expression_long.csv')
mapped=mr[mr.status=='mapped']
check('Fixed tissue test family',len(mr)==22 and len(mapped)==16)
check('Tissue BH correction',np.allclose(stats.false_discovery_control(mapped.p.to_numpy()),mapped.q))
for _,a in mapped.iterrows():
    d=ml[ml.gene==a.gene].pivot(index='pair',columns='group',values='expression');delta=d.Tumor-d.Adjacent
    check(a.gene+' paired test',len(delta)==60 and np.isclose(np.median(delta),a.median_paired_difference_log2) and np.isclose(stats.wilcoxon(delta).pvalue,a.p))
en=pd.read_csv(R/'miRNA_network_neighborhood_all_enrichment.csv.gz')
for source,df in en.groupby('source'):
    check(source+' complete ten-query test family',df.rna.nunique()==10 and df.groupby('rna').term_id.nunique().nunique()==1)
    check(source+' independent BH',np.allclose(stats.false_discovery_control(df.p.to_numpy()),df.q_across_top10))
for _,a in en.sample(100,random_state=20261103).iterrows():
    k=int(a.overlap);n=int(a.n_query);M=int(a.M_term);N=int(a.N_background)
    pf=stats.fisher_exact([[k,n-k],[M-k,N-M-n+k]],alternative='greater').pvalue
    check('Fisher vs hypergeometric '+a.rna+' '+a.term_id,np.isclose(pf,a.p,rtol=1e-9,atol=1e-15))
annotations=[]
for platform,count in [('GPL18941',2555),('GPL19117',36353),('GPL6244',33297)]:
    path=W/'raw'/f'{platform}_annotation.tsv';a=pd.read_csv(path,sep='\t',dtype=str)
    check(platform+' annotation unique rows',len(a)==count and a.ID.nunique()==count)
    full=W/'raw'/f'{platform}_family.soft.gz';src=full if full.exists() else Path(str(full)+'.part')
    # Stop at the explicit table terminator, before the incomplete remainder.
    if src.exists():
        lines=[];active=False;end=False
        with gzip.open(src,'rt',encoding='utf-8') as f:
            for line in f:
                if line.startswith('!platform_table_end'):end=True;break
                if active:lines.append(line)
                if line.startswith('!platform_table_begin'):active=True
        parsed=pd.read_csv(io.StringIO(''.join(lines)),sep='\t',dtype=str)
        check(platform+' complete annotation section',end and parsed.equals(a))
    annotations.append({'platform':platform,'rows':count,'annotation_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_url':f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={platform}','source_transfer':'complete family' if platform=='GPL18941' else 'family transfer interrupted after complete platform_table_end; only verified complete annotation section retained'})
pub=pd.read_csv(W/'inputs/snapshots/published_rankings_all_methods.csv')
pos=pd.read_csv(R/'top10_candidates_public_rank_positions.csv')
for _,a in pos.iterrows():
    for method in pub:
        hit=np.flatnonzero(pub[method].eq(a.RNA).to_numpy())
        value=a[method+'_public_position']
        check('Public position '+method+' '+a.RNA,(len(hit)==0 and pd.isna(value)) or (len(hit)>0 and hit[0]+1==value))
(W/'inputs/platform_annotation_provenance.json').write_text(json.dumps(annotations,ensure_ascii=False,indent=2),encoding='utf-8')
summary={'checks':len(checks),'all_passed':all(a['passed'] for a in checks),'scope':'Numeric integrity, candidate retention, mapping and source tracing; does not imply clinical replication','results':checks}
(R/'verification_report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='results'}))
