"""输出全3164节点排名、末10周期平均修正和评估指标。"""
from .runtime import *
from .evaluation import *
from .ranker import aggregate_rankings

def evaluate(ranker,out,seed,cycles):
    selected=list(range(max(1,cycles-WINDOW+1),cycles+1))
    parts=[dict(np.load(out/f'ranking_components_cycle{c:03d}.npz')) for c in selected]
    score,prob,residual=aggregate_rankings(parts)
    data=ranker.graph.data;order=np.lexsort((np.arange(data.nodes),-score))
    labels=load_labels(data)
    frame=data.mapping.iloc[order].copy();frame.insert(0,'rank',np.arange(1,data.nodes+1))
    frame['ranking_score']=score[order]
    frame['unsharpened_reference_probability']=prob[order]
    frame['mean_type_centered_residual']=residual[order]
    frame['historical_candidate_feature']=ranker.anchor_mask.cpu().numpy()[order].astype(int)
    frame['known_label_evaluation_only']=labels[order]
    frame.to_csv(out/'rna_ranking.csv',index=False,encoding='utf-8-sig')
    rows=metrics('R2Rank',seed,order,labels,data,'fixed last 10 cycles; all 3164 nodes')
    baselines=baseline_orders(data)
    for method,ranking in baselines.items():
        rows.extend(metrics(method,'released',ranking,labels,data,'published name-aligned ranking'))
    pd.DataFrame(rows).to_csv(out/'biomarker_metrics.csv',index=False,encoding='utf-8-sig')
    write_json(out/'ranking_audit.json',{'labels_only_after_all_updates':True,'window_cycles':selected,
        'single_global3164_list':True,'prefix_sets_locked':False,
        'baseline_valid_lengths':{k:len(v) for k,v in baselines.items()},
        'control_type_gate_not_used_in_reference':True,'temperature':1.})
    emit({'phase':'evaluation','seed':seed,'metrics':rows})
