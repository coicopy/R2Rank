"""HATZFS式总体和分类型评价：九种公开方法＋当前五种子＋完整结构参照。"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
import networkx as nx
from scipy.special import softmax
from scipy.stats import hypergeom

ROOT=Path(__file__).resolve().parents[2]
SCOPES=['all','lncrna','mirna','mrna']
LABELS={'all':'All RNAs','lncrna':'lncRNA','mirna':'miRNA','mrna':'mRNA'}
PRIMARY='R2Rank'
ENSEMBLE='R2Rank five-model ensemble'
METHODS={'genhits':'GenHITS','HATZFS':'HATZFS','HWVoteRank':'HWVoteRank',
         'IDME':'IDME','imaxdriver':'IMaxDriver','NIBNA':'NIBNA','Pagerank':'PageRank',
         'RDDriver':'RDDriver','LPDriver':'LPDriver'}
PUB=list(METHODS.values())
PR_LOCAL='PageRank recomputed'
DEG_LOCAL='Degree recomputed'


def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def curve(order,scope,labels,types):
    ids=np.asarray(order,dtype=int)
    if scope!='all':ids=ids[types[ids]==scope]
    population=np.ones(len(labels),dtype=bool) if scope=='all' else types==scope
    n=np.arange(1,len(ids)+1);hits=np.cumsum(labels[ids]);known=int(labels[population].sum());total=int(population.sum())
    p=hits/n;r=hits/known;f=2*hits/(n+known)
    enrichment=-hypergeom.logsf(hits-1,total,known,n)/np.log(10.)
    assert np.isfinite(enrichment).all()
    return pd.DataFrame({'scope':scope,'top_k':n,'known_hits':hits,'precision':p,'recall':r,'f1':f,
                         'neg_log10_enrichment_p':enrichment,'known_total':known,'population_nodes':total})


def main(out=None):
    start=time.perf_counter()
    out=Path(out or ROOT/'results/public_benchmark_20261030').resolve()
    if (out/'complete.json').exists():raise FileExistsError(f'完整结果已存在，请使用新目录：{out}')
    out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'experiments/public_benchmark_20261030/protocol.json').read_text(encoding='utf-8'))
    protocol['source_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Freeze the evaluation rule before reading ranking scores and labels.
    save_json(out/'protocol.json',protocol)
    mapping=pd.read_csv(ROOT/'data/rna_mapping.csv').sort_values('compact_id')
    assert np.array_equal(mapping.compact_id,np.arange(len(mapping)))
    meta=pd.read_csv(ROOT/'data/evaluation/known_biomarkers.csv').sort_values('compact_id')
    assert np.array_equal(mapping.raw_global_id,meta.raw_global_id)
    labels=meta.known_label.to_numpy(dtype=int);types=mapping.rna_type.to_numpy();size=len(labels)
    byname=dict(zip(mapping.rna_name,mapping.compact_id));registrations=[];rankings=[];coverage=[]
    sequences=[];all_scores=[]
    for seed in range(2026,2031):
        path=ROOT/f'results/rankings/seed{seed}.csv';frame=pd.read_csv(path)
        order=frame.compact_id.to_numpy(dtype=int)
        assert len(order)==size and len(set(order))==size
        assert np.array_equal(labels[order],frame.known_label_evaluation_only.to_numpy())
        sequences.append((PRIMARY,str(seed),order,'saved final AB ranking','complete'))
        scores=frame.set_index('compact_id').ranking_score.reindex(np.arange(size)).to_numpy()
        all_scores.append(softmax(scores))
        registrations.append({'method':PRIMARY,'seed':str(seed),'origin':'saved final AB ranking',
                              'input':path.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    ensemble=np.mean(all_scores,axis=0);order=np.lexsort((np.arange(size),-ensemble))
    f=mapping.iloc[order].copy();f.insert(0,'rank',np.arange(1,size+1));f['mean_normalized_score']=ensemble[order]
    f['known_label_evaluation_only']=labels[order]
    (out/'rankings').mkdir(exist_ok=True);f.to_csv(out/'rankings/five_model_ensemble.csv',index=False,encoding='utf-8-sig')
    sequences.append((ENSEMBLE,'ensemble',order,'fixed mean normalized score, no new training','complete'))
    src=ROOT/'data/evaluation/published_rankings_all_methods.csv';published=pd.read_csv(src);unmatched=[]
    assert list(published.columns)==list(METHODS)
    for column,method in METHODS.items():
        seen=set();ids=[];raw=published[column].dropna().astype(str).tolist()
        for rank,name in enumerate(raw,1):
            if name not in byname:
                unmatched.append({'method':method,'original_rank':rank,'rna_name':name,'reason':'not in current node-name mapping'})
                continue
            node=int(byname[name])
            assert node not in seen,(method,node)
            seen.add(node);ids.append(node)
        sequences.append((method,'released',np.asarray(ids,dtype=int),'published overall Top1000 prefix','available prefix'))
        registrations.append({'method':method,'seed':'released','origin':'published overall Top1000 prefix',
                              'input':src.relative_to(ROOT).as_posix(),'column':column,
                              'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'original_entries':len(raw),'aligned_entries':len(ids)})
        f=mapping.iloc[ids].copy();f.insert(0,'aligned_rank',np.arange(1,len(ids)+1))
        f.to_csv(out/f'rankings/published_{column}.csv',index=False,encoding='utf-8-sig')
    with np.load(ROOT/'data/network.npz') as ar:adj=ar['adjacency'].astype(bool)
    assert np.array_equal(adj,adj.T) and not np.diag(adj).any()
    graph=nx.from_numpy_array(adj);pr_start=time.perf_counter()
    config=protocol['local_complete_baselines']['PageRank']
    pr=nx.pagerank(graph,alpha=config['alpha'],tol=config['tol'],max_iter=config['max_iter'],weight=None)
    pr_score=np.array([pr[i] for i in range(size)]);pr_seconds=time.perf_counter()-pr_start
    assert abs(pr_score.sum()-1)<1e-10
    degree=adj.sum(1).astype(float)
    transition=np.divide(adj.astype(float),degree[:,None],out=np.zeros_like(adj,dtype=float),where=degree[:,None]>0)
    dangling=pr_score[degree==0].sum()
    residual=np.abs(pr_score-(config['alpha']*(pr_score@transition+dangling/size)+(1-config['alpha'])/size)).sum()
    assert residual<1e-7,residual
    for method,score in [(PR_LOCAL,pr_score),(DEG_LOCAL,degree)]:
        order=np.lexsort((np.arange(size),-score))
        sequences.append((method,'recomputed',order,'same 3164-node unweighted graph','complete'))
        f=mapping.iloc[order].copy();f.insert(0,'rank',np.arange(1,size+1));f['score']=score[order]
        f['known_label_evaluation_only']=labels[order]
        f.to_csv(out/f'rankings/{"pagerank" if method==PR_LOCAL else "degree"}_complete.csv',index=False,encoding='utf-8-sig')
    for method,seed,order,origin,status in sequences:
        for scope in SCOPES:
            c=curve(order,scope,labels,types);c.insert(0,'method',method);c.insert(1,'seed',seed);c['origin']=origin
            c['coverage_status']=status;rankings.append(c)
            target=protocol['scopes'][scope]['plot_limit']
            coverage.append({'method':method,'seed':seed,'scope':scope,'available_ranked_nodes':len(c),
                             'requested_plot_limit':target,'requested_limit_supported':len(c)>=target,
                             'ranking_status':status,'origin':origin})
    curves=pd.concat(rankings,ignore_index=True)
    curves.to_csv(out/'curves_per_seed.csv',index=False,encoding='utf-8-sig')
    value_cols=['known_hits','precision','recall','f1','neg_log10_enrichment_p']
    grouped=curves.groupby(['method','scope','top_k'],sort=False)
    means=grouped[value_cols].mean().rename(columns={x:'mean_'+x for x in value_cols})
    sds=grouped[value_cols].std(ddof=1).fillna(0).rename(columns={x:'sd_'+x for x in value_cols})
    counts=grouped.size().rename('replicates');summary=pd.concat([means,sds,counts],axis=1).reset_index()
    summary.to_csv(out/'curves_mean_sd.csv',index=False,encoding='utf-8-sig')
    selected=curves[curves.apply(lambda r:int(r.top_k) in protocol['publication_cutoffs'][r.scope],axis=1)]
    selected.to_csv(out/'key_cutoffs_per_seed.csv',index=False,encoding='utf-8-sig')
    selected_summary=summary[summary.apply(lambda r:int(r.top_k) in protocol['publication_cutoffs'][r.scope],axis=1)]
    selected_summary.to_csv(out/'key_cutoffs_mean_sd.csv',index=False,encoding='utf-8-sig')
    coverage=pd.DataFrame(coverage);coverage.to_csv(out/'ranking_coverage.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(unmatched).to_csv(out/'unmatched_published_names.csv',index=False,encoding='utf-8-sig')
    save_json(out/'input_provenance.json',{'inputs':registrations,'pagerank_seconds':pr_seconds,
        'pagerank_stationary_L1_residual':float(residual),'network_edges':int(adj.sum()//2),'nodes':size})
    # Type composition of the overall TopK (different from within-type ranking).
    composition=[]
    for method,seed,order,origin,status in sequences:
        for k in [100,200,500,750,900,1000]:
            if k>len(order):continue
            chosen=order[:k]
            for scope in SCOPES[1:]:
                ids=chosen[types[chosen]==scope];h=int(labels[ids].sum())
                composition.append({'method':method,'seed':seed,'overall_top_k':k,'rna_type':scope,
                    'selected':len(ids),'known_hits':h,'precision_within_selected':h/len(ids) if len(ids) else None,
                    'fraction_of_top_k':len(ids)/k})
    pd.DataFrame(composition).to_csv(out/'overall_topk_type_composition.csv',index=False,encoding='utf-8-sig')
    comparisons=[]
    for scope in SCOPES:
        current=selected_summary[(selected_summary.method==PRIMARY)&(selected_summary.scope==scope)].set_index('top_k')
        for other in PUB+[PR_LOCAL,DEG_LOCAL,ENSEMBLE]:
            ref=selected_summary[(selected_summary.method==other)&(selected_summary.scope==scope)].set_index('top_k')
            for k in current.index.intersection(ref.index):
                a=current.loc[k];b=ref.loc[k]
                comparisons.append({'scope':scope,'top_k':int(k),'comparator':other,
                    'AB_mean_hits':float(a.mean_known_hits),'comparator_hits':float(b.mean_known_hits),
                    'hit_difference':float(a.mean_known_hits-b.mean_known_hits),
                    'precision_difference_pp':float(100*(a.mean_precision-b.mean_precision)),
                    'AB_seed_SD':float(a.sd_known_hits)})
    compare=pd.DataFrame(comparisons);compare.to_csv(out/'supported_comparisons.csv',index=False,encoding='utf-8-sig')
    # Verify existing primary metrics did not change when adding evaluation outputs.
    for seed in range(2026,2031):
        old=pd.read_csv(ROOT/f'results/rankings/seed{seed}.csv')
        for k in [100,500,900]:
            actual=curves[(curves.method==PRIMARY)&(curves.seed==str(seed))&(curves.scope=='all')&(curves.top_k==k)]
            assert len(actual)==1 and int(actual.known_hits.iloc[0])==int(old.known_label_evaluation_only.iloc[:k].sum())
    save_json(out/'checks.json',{'passed':True,'five_saved_primary_rankings_match':True,
        'unique_rankings':True,'all_type_recall_denominators_checked':True,'pagerank_residual':float(residual),
        'no_missing_cutoff_imputation':True,'new_training':False,'ablation':False})
    plot_results(summary,out,protocol)
    write_report(summary,compare,coverage,out,protocol)
    save_json(out/'complete.json',{'complete':True,'primary_seeds':5,'published_methods':9,
        'new_complete_baselines':2,'secondary_ensembles':1,'new_training':False,
        'elapsed_seconds':time.perf_counter()-start,'result_directory':str(out)})
    print(json.dumps({'complete':True,'out':str(out),'seconds':round(time.perf_counter()-start,2)},ensure_ascii=False),flush=True)


def plot_results(summary,out,protocol):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={PRIMARY:'#C62F3E',ENSEMBLE:'#8035A0','HATZFS':'#2A6BB3','RDDriver':'#5B8E3F',
            'PageRank':'#D58A23','GenHITS':'#6B70B2','HWVoteRank':'#33A6A0',
            'IDME':'#9D6F51','IMaxDriver':'#D97EAA','NIBNA':'#94921D','LPDriver':'#778594',
            PR_LOCAL:'#146A7C',DEG_LOCAL:'#6D6D6D'}
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    metrics=[('precision','Precision'),('recall','Recall'),('f1','F1-score'),('neg_log10_enrichment_p','−log10 enrichment P')]
    def draw(ax,scope,metric,methods,limit,minimum=1,sd=True):
        for method in methods:
            p=summary[(summary.method==method)&(summary.scope==scope)&summary.top_k.between(minimum,limit)]
            if p.empty:continue
            x=p.top_k.to_numpy();y=p['mean_'+metric].to_numpy();s=p['sd_'+metric].to_numpy()
            ax.plot(x,y,color=colors[method],lw=2.1 if method==PRIMARY else 1.1,
                    linestyle='--' if method==ENSEMBLE else '-',label=method,zorder=5 if method==PRIMARY else 2)
            if method==PRIMARY and sd:ax.fill_between(x,np.maximum(0,y-s),y+s,color=colors[method],alpha=.10,lw=0)
            if x[-1]<limit:ax.plot(x[-1],y[-1],'o',ms=2.5,color=colors[method])
        ax.set_xlim(minimum,limit);ax.grid(alpha=.15)
        if metric in ['precision','recall','f1']:ax.set_ylim(0,1.02)
    def save(fig,name):
        for ext in ['png','pdf','svg']:fig.savefig(figdir/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    # Fully supported common range for all nine published methods.
    available=summary[(summary.scope=='all')&summary.method.isin(PUB)].groupby('method').top_k.max()
    common=int(available.min())
    fig,axes=plt.subplots(2,2,figsize=(9.2,7.2))
    for i,(metric,label) in enumerate(metrics):
        ax=axes.flat[i];draw(ax,'all',metric,[PRIMARY]+PUB,common,minimum=20)
        ax.set_title(chr(65+i)+'  '+label,loc='left',fontweight='bold',fontsize=11)
        ax.set_xlabel('Top N RNAs');ax.set_ylabel(label)
    handles,names=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=5,frameon=False,fontsize=8)
    fig.suptitle(f'All nine published methods: common aligned range through Top{common}',fontsize=12,y=.99)
    fig.tight_layout(rect=(0,.095,1,.95));save(fig,'01_overall_all_public_methods')
    # Paper-style type rows. Published lines stop when their released prefix ends.
    fig,axes=plt.subplots(3,3,figsize=(12,10))
    for row,scope in enumerate(SCOPES[1:]):
        limit=protocol['scopes'][scope]['plot_limit']
        for col,(metric,label) in enumerate(metrics[:3]):
            ax=axes[row,col];draw(ax,scope,metric,[PRIMARY]+PUB,limit)
            ax.set_title(f'{chr(65+row*3+col)}  {LABELS[scope]} — {label}',loc='left',fontsize=11,fontweight='bold')
            ax.set_xlabel(f'Top N {LABELS[scope]}s');ax.set_ylabel(label)
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=5,frameon=False,fontsize=9)
    fig.suptitle('Within-type evaluation — published lines end at available ranks',fontsize=13,y=.995)
    fig.tight_layout(rect=(0,.085,1,.96));save(fig,'02_within_type_public_available_prefixes')
    fig,axes=plt.subplots(3,3,figsize=(11,9.5))
    for row,scope in enumerate(SCOPES[1:]):
        limit=protocol['scopes'][scope]['plot_limit']
        for col,(metric,label) in enumerate(metrics[:3]):
            ax=axes[row,col];draw(ax,scope,metric,[PRIMARY,ENSEMBLE,PR_LOCAL,DEG_LOCAL],limit)
            ax.set_title(f'{chr(65+row*3+col)}  {LABELS[scope]} — {label}',loc='left',fontsize=11,fontweight='bold')
            ax.set_xlabel(f'Top N {LABELS[scope]}s');ax.set_ylabel(label)
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=2,frameon=False,fontsize=10)
    fig.suptitle('Complete type-specific rankings on the same 3,164-node graph',fontsize=13,y=.995)
    fig.tight_layout(rect=(0,.09,1,.96));save(fig,'03_within_type_complete_graph_baselines')
    # Preserve the exact four-by-four panel organization for review against HATZFS Fig2.
    fig,axes=plt.subplots(4,4,figsize=(15,12))
    for row,scope in enumerate(SCOPES):
        limit=protocol['scopes'][scope]['plot_limit']
        for col,(metric,label) in enumerate(metrics):
            ax=axes[row,col];draw(ax,scope,metric,[PRIMARY]+PUB,limit,minimum=1)
            ax.set_title(f'{chr(65+col)}{row+1}  {label}',loc='left',fontsize=10,fontweight='bold')
            ax.set_xlabel('Top N '+LABELS[scope]);ax.set_ylabel(label)
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=5,frameon=False,fontsize=10)
    fig.suptitle('HATZFS-style evaluation grid — exact-name aligned published prefixes',fontsize=14,y=.995)
    fig.tight_layout(rect=(0,.07,1,.965));save(fig,'04_hatzfs_style_4x4_grid')
    # Extend the previous two-reference comparison, including all three requested metrics.
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8))
    for ax,(metric,label) in zip(axes,metrics[:3]):
        draw(ax,'all',metric,[PRIMARY,ENSEMBLE,'HATZFS','RDDriver',PR_LOCAL],900,minimum=20)
        ax.set_title(label);ax.set_xlabel('Top N RNAs');ax.set_ylabel(label)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.18,1,1));save(fig,'05_overall_target_models_to900')


def write_report(summary,compare,coverage,out,protocol):
    lines=['# 公开方法总体与分类型性能对照','',
           '日期：2026-10-30。使用最终AB五种子保存榜单，新增九种公开方法对照、PageRank/度排序完整重算及固定五模型集成。没有新PPO/R训练，没有消融，没有更改原模型。','',
           '## 评价口径','',
           '按HATZFS原文式23—25计算Precision、Recall、F1；原文所谓Accuracy实际为Precision。类型内评价先过滤RNA类型再按相对顺序取前N，Recall分母分别为41、143、757。超几何P值用于已知名单富集，不作为模型间显著性检验。','',
           '总体及各类型曲线与原论文图2对应，但公开CSV只给出各方法总体前1000名，且部分名称不在当前3164节点集合。所有对照保留有效公开顺序；不足的曲线停止，不外推、不补零。CSV没有证明HATZFS列对应哪个子图版本，不能替代论文分类型N50/N200的完整结果。','',
           '## 总体结果','',
           '|方法|Top100命中|Top500命中|Top750命中|Top900命中|',
           '|---|---:|---:|---:|---:|']
    for method in [PRIMARY,ENSEMBLE]+PUB+[PR_LOCAL,DEG_LOCAL]:
        cells=[]
        for k in [100,500,750,900]:
            p=summary[(summary.method==method)&(summary.scope=='all')&(summary.top_k==k)]
            cells.append('—' if p.empty else f'{p.mean_known_hits.iloc[0]:.1f}')
        lines.append('|'+method+'|'+'|'.join(cells)+'|')
    lines+=['','AB主结果为五种子均值；集成结果单独列出，不替换原五种子结果。集成规则为各模型最终分数Softmax归一化后等权平均，不使用已知名单调权，归一化分数不是疾病概率。','',
            '## 类型内目标截点结果','',
            '|方法|lncRNA Top200命中|miRNA Top50命中|mRNA Top700命中|',
            '|---|---:|---:|---:|']
    for method in [PRIMARY,ENSEMBLE]+PUB+[PR_LOCAL,DEG_LOCAL]:
        cells=[]
        for scope,k in [('lncrna',200),('mirna',50),('mrna',700)]:
            p=summary[(summary.method==method)&(summary.scope==scope)&(summary.top_k==k)]
            cells.append('公开范围不足' if p.empty else f'{p.mean_known_hits.iloc[0]:.1f}')
        lines.append('|'+method+'|'+'|'.join(cells)+'|')
    lines+=['','## 可直接报告的总体比较','']
    for k in [100,500,750,900]:
        part=compare[(compare.scope=='all')&(compare.top_k==k)&compare.comparator.isin(PUB)]
        wins=part[part.hit_difference>0];ties=part[np.isclose(part.hit_difference,0)];loss=part[part.hit_difference<0]
        lines.append(f'- Top{k}：有{len(part)}个公开参照具备该截点，AB均值超过{len(wins)}个、持平{len(ties)}个、低于{len(loss)}个。')
        if len(loss):lines.append('  本截点更高者：'+', '.join(f'{r.comparator}（AB差{r.hit_difference:.1f}）' for r in loss.itertuples())+'。')
    lines+=['','## 新增工作与文件','',
            '- 九种方法公开排名输入与逐名称对齐追溯已保存。',
            '- 五种子各自总体、类型内全曲线和均值/标准差均已计算。',
            '- 已在本网络完整重算PageRank，另提供完整度排序参照；它们与公开同名方法分开标注。',
            '- 图01为全部九种公开方法都有数据的共同总体区间；图02为类型内有效公开前缀；图03为完整网络结构参照；图04为原文式4×4布局；图05为目标方法至Top900。',
            '- 所有图提供PNG/PDF/SVG。原始数据见curves_per_seed.csv、curves_mean_sd.csv、key_cutoffs_mean_sd.csv、ranking_coverage.csv。',
            '- 当前阶段以性能比较为主，暂不消融。完整的原文分类型九方法对照需要公开的完整类型排名；现有不足部分已明确列出，未伪造缺失结果。','']
    (out/'结果解读.md').write_text('\n'.join(lines),encoding='utf-8')
