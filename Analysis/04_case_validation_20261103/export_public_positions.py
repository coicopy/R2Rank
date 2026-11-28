from pathlib import Path
import torch
import pandas as pd
W=Path(__file__).resolve().parent;S=W/'inputs/snapshots'
r=pd.read_csv(S/'R2Rank_full_ranking.csv').sort_values('rank');r['type_rank']=r.groupby('rna_type').cumcount()+1
top=r[r.rna_type=='mirna'].head(10);pub=pd.read_csv(S/'published_rankings_all_methods.csv');out=[]
for _,a in top.iterrows():
 row={'RNA':a.rna_name,'R2Rank_overall':a['rank'],'R2Rank_within_miRNA':a.type_rank}
 for method in pub:
  seq=pub[method].dropna().astype(str).tolist();mir=[n for n in seq if n.startswith('hsa-')]
  row[method+'_public_position']=seq.index(a.rna_name)+1 if a.rna_name in seq else None
  row[method+'_available_miRNA_position']=mir.index(a.rna_name)+1 if a.rna_name in mir else None
 out.append(row)
pd.DataFrame(out).to_csv(W/'results/top10_candidates_public_rank_positions.csv',index=False)
print('Public positions retained; absent entries remain missing, never zero.')
