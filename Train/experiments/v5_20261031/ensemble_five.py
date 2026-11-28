"""Five-model ensembles evaluated separately from mean single-seed metrics.

All rules are label-free and equally weight seeds. Three generic score fusion
rules are reported in full; percentile averaging is the primary calibrated rule.
"""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_v5 import np,pd,Data,write_json,preserved_hashes,sha,TYPES
from scipy.special import softmax

OUT=ROOT/'results/v5_20261031_five_model_ensemble'
OUT.mkdir(exist_ok=False);data=Data('cpu');n=data.nodes;ids=np.arange(n)
before=preserved_hashes();write_json(OUT/'preserved_inputs_before.json',before)
families={'AB':[],'V5':[],'V5_TC':[]};inputs={}
for seed in range(2026,2031):
 old=ROOT/f'results/rankings/seed{seed}.csv'
 families['AB'].append(pd.read_csv(old).sort_values('compact_id').ranking_score.to_numpy())
 folder='v5_20261031_three_seeds' if seed<2029 else 'v5_20261031_extra_two_seeds'
 path=ROOT/f'results/{folder}/seed{seed}/final_components.npz'
 with np.load(path) as z:raw=z['score'].copy();base=z['base'].copy()
 families['V5'].append(raw)
 ref_order=np.lexsort((ids,-base));slots=np.empty(n,dtype=int);slots[ref_order]=np.arange(n)
 final_slots=np.empty(n,dtype=int)
 for t in range(3):
  pool=ids[data.true_types==t];learned=pool[np.lexsort((pool,-raw[pool]))]
  final_slots[learned]=np.sort(slots[pool])
 # Restore the reference score quantiles, rather than exponentiating a negative rank.
 families['V5_TC'].append(base[ref_order[final_slots]])
 inputs[str(old.relative_to(ROOT))]=sha(old);inputs[str(path.relative_to(ROOT))]=sha(path)
scores={}
for family,values in families.items():
 a=np.stack(values);ranks=[]
 for row in a:
  order=np.lexsort((ids,-row));v=np.empty(n);v[order]=np.linspace(1,0,n);ranks.append(v)
 scores[family+'_mean_score']=a.mean(0)
 scores[family+'_mean_probability']=softmax(a,axis=1).mean(0)
 scores[family+'_mean_percentile']=np.mean(ranks,axis=0)
write_json(OUT/'protocol.json',{'seeds':list(range(2026,2031)),'equal_weight':.2,
 'primary':'V5_TC_mean_percentile','rules':list(scores),
 'score_fusion':'mean actual scores; mean global-softmax scores; mean descending rank percentiles',
 'HATZFS_paper':'five models per subgraph size, average node scores then rank; Section3.3 PDFpage6',
 'same_as_mean_individual_metrics':False,'new_training':'only V5 R for seeds2029/2030; AB unchanged',
 'no_biomarker_labels_in_fusion':True,'source_sha256':inputs,
 'all_rules_reported':True,'uncertainty':'one aggregate ranking per rule; no fabricated seed SD',
 'analysis_status':'exploratory evaluation on a previously inspected benchmark',
 'paper_values':'digitized descriptive estimates; not exact baseline outputs'})
from rna_controlrank.evaluation import load_labels
labels=load_labels(data);rows=[];curves=[]
for method,score in scores.items():
 order=np.lexsort((ids,-score));table=data.mapping.iloc[order].copy()
 table.insert(0,'rank',np.arange(1,n+1));table['score']=score[order]
 table['known_label_evaluation_only']=labels[order]
 table.to_csv(OUT/(method+'_ranking.csv'),index=False,encoding='utf-8-sig')
 for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
  subset=order if scope=='all' else order[data.true_types[order]==TYPES.index(scope)]
  denominator=941 if scope=='all' else int(labels[data.true_types==TYPES.index(scope)].sum())
  for k,h in enumerate(np.cumsum(labels[subset[:cap]]),1):
   record={'method':method,'scope':scope,'top_k':k,'hits':int(h),'precision':h/k,
     'recall':h/denominator,'f1':2*h/(k+denominator),'n_models':5,'n_aggregate_rankings':1}
   curves.append(record)
   if (scope=='all' and k in [100,500,900,1000]) or k==cap:rows.append(record)
pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(curves).to_csv(OUT/'curves.csv',index=False,encoding='utf-8-sig')
write_json(OUT/'preservation_checks.json',{'passed':before==preserved_hashes(),'old_files_checked':len(before)})
print(pd.DataFrame(rows).pivot(index='method',columns=['scope','top_k'],values='hits').to_string())
