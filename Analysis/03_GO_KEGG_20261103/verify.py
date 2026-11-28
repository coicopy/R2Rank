from pathlib import Path
import hashlib,json
import torch
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
W=Path(__file__).resolve().parent
d=pd.read_csv(W/'results/all_tested_terms.csv')
assert len(d)==12217*3
assert not d.duplicated(['candidate_set','source','term_id']).any()
assert ((d.q_BH>=d.p_raw-1e-15)&(d.q_BH<=1)).all()
assert (d.significant_BH==(d.q_BH<.05)).all()
# Independent Fisher exact check of top rows and a reproducible sample.
test=pd.concat([d.nsmallest(20,'p_raw'),d.sample(80,random_state=20261103)]).drop_duplicates(['candidate_set','term_id'])
errs=[]
for r in test.itertuples():
 x,n,M,N=r.overlap_x,r.candidate_annotated_n,r.background_term_M,r.background_annotated_N
 p=fisher_exact([[x,n-x],[M-x,N-M-n+x]],alternative='greater').pvalue
 errs.append(abs(p-r.p_raw))
assert max(errs)<1e-12
rank=Path('D:/R2Rank/final_model/results/R2Rank_full_ranking.csv')
rankhash=hashlib.sha256(rank.read_bytes()).hexdigest()
assert rankhash=='c8e87e4ea5d3e3100958894eca1af01938e5fa2383afaa4aa113983c2549ae20'
report={'tested_rows':len(d),'duplicate_term_rows':0,'fisher_crosscheck_rows':len(test),'max_absolute_p_difference':max(errs),'all_primary_q_valid':True,'model_ranking_unchanged':True,'final_ranking_sha256':rankhash,'primary_significant_by_cutoff_source':d[d.significant_BH].groupby(['candidate_set','source']).size().to_dict()}
report['primary_significant_by_cutoff_source']={str(k):int(v) for k,v in report['primary_significant_by_cutoff_source'].items()}
(W/'results/verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
