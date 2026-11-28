"""从五种子最终榜单生成论文表格和PNG/PDF/SVG图；不挑选最佳种子。"""
from .runtime import *
from .data import Data
from .evaluation import load_labels,baseline_orders,metrics


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=Data('cpu');labels=load_labels(data);baselines=baseline_orders(data)
    tables=ROOT/'results/tables';figures=ROOT/'results/figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    metric_rows=[];curves=[];sets={}
    for seed in range(2026,2031):
        frame=pd.read_csv(ROOT/f'results/rankings/seed{seed}.csv')
        order=frame.compact_id.to_numpy(dtype=int)
        assert len(order)==data.nodes and len(set(order))==data.nodes
        assert np.array_equal(frame.known_label_evaluation_only.to_numpy(),labels[order])
        metric_rows.extend(metrics('R2Rank',seed,order,labels,data,'saved A-continuation run'))
        sets[seed]=order
        hits=np.cumsum(labels[order[:900]])
        for k,h in enumerate(hits,1):curves.append({'method':'R2Rank','seed':str(seed),'top_k':k,'hits':int(h),'precision':h/k})
    for method,order in baselines.items():
        metric_rows.extend(metrics(method,'released',order,labels,data,'published name-aligned ranking'))
        hits=np.cumsum(labels[order[:900]])
        for k,h in enumerate(hits,1):curves.append({'method':method,'seed':'released','top_k':k,'hits':int(h),'precision':h/k})
    metrics_df=pd.DataFrame(metric_rows);curve_df=pd.DataFrame(curves)
    metrics_df.to_csv(tables/'per_seed_metrics.csv',index=False,encoding='utf-8-sig')
    curve_df.to_csv(tables/'precision_per_seed.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for (method,k),part in metrics_df.groupby(['method','top_k'],sort=False):
        summary.append({'method':method,'top_k':k,'seeds':len(part),
            'mean_hits':part.known_hits.mean(),'sd_hits':part.known_hits.std(ddof=1) if len(part)>1 else 0.,
            'mean_precision':part.known_precision.mean(),'sd_precision':part.known_precision.std(ddof=1) if len(part)>1 else 0.,
            'mean_recall':part.known_recall.mean(),'mean_f1':part.known_f1.mean()})
    summary=pd.DataFrame(summary);summary.to_csv(tables/'mean_metrics.csv',index=False,encoding='utf-8-sig')
    curves_summary=curve_df.groupby(['method','top_k'],sort=False).agg(
        mean_hits=('hits','mean'),mean_precision=('precision','mean'),
        sd_precision=('precision',lambda a:float(a.std(ddof=1)) if len(a)>1 else 0.)).reset_index()
    curves_summary.to_csv(tables/'precision_mean_sd.csv',index=False,encoding='utf-8-sig')
    # Figure-ready type composition at each requested cutoff.
    types=[]
    for seed,order in sets.items():
        for k in [100,500,900]:
            chosen=order[:k]
            for t,name in enumerate(TYPES):
                ids=chosen[data.true_types[chosen]==t]
                types.append({'seed':seed,'top_k':k,'rna_type':name,'count':len(ids),
                    'known_hits':int(labels[ids].sum()),'fraction':len(ids)/k})
    pd.DataFrame(types).to_csv(tables/'rna_type_composition.csv',index=False,encoding='utf-8-sig')
    alignment=[{'method':m,'aligned_rankings':len(o),'compared_through_top_k':900,'origin':'published ranking'} for m,o in baselines.items()]
    pd.DataFrame(alignment).to_csv(tables/'baseline_alignment.csv',index=False,encoding='utf-8-sig')
    tails=[]
    for (method,seed),part in curve_df.groupby(['method','seed']):
        tails.append({'method':method,'seed':seed,'mean_precision_top500_900':part[part.top_k.between(500,900)].precision.mean()})
    pd.DataFrame(tails).to_csv(tables/'tail_precision_per_seed.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
    colors={'R2Rank':'#C3313A','HATZFS':'#2868B2','RDDriver':'#61964A'}
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(figures/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    ks=[100,500,900];x=np.arange(3);width=.24
    for i,method in enumerate(colors):
        part=summary[summary.method==method].set_index('top_k').loc[ks]
        error=part.sd_hits.to_numpy() if method=='R2Rank' else None
        bars=axes[0].bar(x+(i-1)*width,part.mean_hits,width,label=method,color=colors[method],yerr=error,capsize=3)
        for j,(bar,v) in enumerate(zip(bars,part.mean_hits)):
            offset=float(error[j]) if error is not None else 0.
            axes[0].text(bar.get_x()+bar.get_width()/2,v+offset+4,f'{v:.1f}' if method=='R2Rank' else f'{v:.0f}',ha='center',fontsize=8)
        axes[1].bar(x+(i-1)*width,part.mean_precision*100,width,color=colors[method],
                    yerr=part.sd_precision*100 if method=='R2Rank' else None,capsize=3)
    for ax in axes:ax.set_xticks(x,[f'Top{k}' for k in ks]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Known biomarker hits');axes[1].set_ylabel('Precision (%)');axes[0].legend(frameon=False,fontsize=9)
    axes[0].set_title('Mean hits across five seeds');axes[1].set_title('Precision (error bars: seed SD)')
    save(fig,'01_topk_hits_precision')
    for low,name,title in [(20,'02_precision_curve','Precision across ranking cutoffs'),(500,'03_tail_precision','Precision: Top500–900')]:
        fig,ax=plt.subplots(figsize=(7.2,4.8))
        for method,color in colors.items():
            part=curves_summary[(curves_summary.method==method)&(curves_summary.top_k>=low)]
            xx=part.top_k.to_numpy();yy=part.mean_precision.to_numpy();sd=part.sd_precision.to_numpy()
            if method=='R2Rank':
                for seed in range(2026,2031):
                    one=curve_df[(curve_df.method==method)&(curve_df.seed==str(seed))&(curve_df.top_k>=low)]
                    ax.plot(one.top_k,one.precision,color=color,alpha=.16,lw=.7)
                ax.fill_between(xx,np.maximum(0,yy-sd),np.minimum(1,yy+sd),color=color,alpha=.12,label='AB ±1 seed SD')
            ax.plot(xx,yy,color=color,lw=2,label=method)
        ax.set_xlabel('Top N RNAs');ax.set_ylabel('Precision');ax.set_title(title)
        ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9);save(fig,name)
    write_json(ROOT/'results/result_manifest.json',{'generated_from':'five saved final AB rankings; no new training',
        'seeds':list(range(2026,2031)),'method':'R2Rank','metric_positive_labels':941,
        'reported_error_bars':'sample SD across five training seeds; not independent networks',
        'baseline_origin':'published name-aligned ranking','figures':sorted(p.name for p in figures.iterdir()),
        'tables':sorted(p.name for p in tables.iterdir())})
    emit({'paper_results_generated':True,'figures':str(figures),'tables':str(tables)})
