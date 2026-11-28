"""Post-training evaluation only; primary fusion is fixed mean residual."""
from pathlib import Path
import itertools,json,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.data import Data
from rna_controlrank.evaluation import load_labels
OUT=ROOT/'results/v108_20261031_comparison';OUT.mkdir(exist_ok=True)
SOURCE=ROOT/'results/v108_20261031_five_seeds';SEEDS=list(range(2026,2031));IDS=np.arange(3164);K=np.arange(1,1001)
y=load_labels(Data('cpu'));assert y.sum()==941
components=[np.load(SOURCE/f'seed{s}/final_components.npz') for s in SEEDS]
base=components[0]['base'];deltas=np.stack([x['correction'] for x in components]);values=np.stack([x['score'] for x in components])
assert all(np.array_equal(c['base'],base) for c in components)
con=np.load(SOURCE/'ordinal_constraints.npz');a,b,lo=con['winner'],con['loser'],con['lower']
def metric(score,method,seed):
    order=np.lexsort((IDS,-score));hits=np.cumsum(y[order[:1000]])
    frame=pd.DataFrame({'method':method,'seed':str(seed),'top_k':K,'hits':hits,'precision':hits/K,
        'recall':hits/941,'f1':2*hits/(K+941)})
    return frame,{'method':method,'seed':str(seed),'tail_precision':float(np.mean(hits[499:]/K[499:])),
        **{f'hits_{k}':int(hits[k-1]) for k in [100,500,900,1000]}}
curves=[];rows=[]
for s,v in zip(SEEDS,values):
    f,r=metric(v,'V10.8',s);curves.append(f);rows.append(r)
fused=base+deltas.mean(0)
for name,v in [('V10.1',base),('V10.8',fused)]:
    f,r=metric(v,name,'ensemble');curves.append(f);rows.append(r)
    order=np.lexsort((IDS,-v));pd.DataFrame({'rank':np.arange(1,3165),'compact_id':order,'score':v[order]}).to_csv(OUT/f'{name}_ensemble_ranking.csv',index=False)
leave=[]
for i,seed in enumerate(SEEDS):
    _,r=metric(base+np.delete(deltas,i,axis=0).mean(0),'V10.8',f'without_{seed}');leave.append(r)
paper=pd.read_csv(ROOT/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
ph=paper[(paper.method=='HATZFS')&(paper.scope=='all')].sort_values('top_k')
hat=np.interp(K,ph.top_k,ph.mean_precision)
cf=pd.concat(curves,ignore_index=True);rf=pd.DataFrame(rows);lf=pd.DataFrame(leave)
cf.to_csv(OUT/'curves.csv',index=False);rf.to_csv(OUT/'metrics.csv',index=False);lf.to_csv(OUT/'leave_one_seed_out.csv',index=False)
fnew=cf[(cf.method=='V10.8')&(cf.seed=='ensemble')].precision.to_numpy();fold=cf[(cf.method=='V10.1')&(cf.seed=='ensemble')].precision.to_numpy()
summary={'primary_fusion':'frozen V10.1 consensus + mean residual (no second percentile transform)',
 'tail_mean':float(fnew[499:].mean()),'old_tail_mean':float(fold[499:].mean()),'paper_estimated_tail_mean':float(hat[499:].mean()),
 'vs_old_above_equal_below':[int(np.sum(fnew[499:]>fold[499:]+1e-12)),int(np.sum(np.abs(fnew[499:]-fold[499:])<=1e-12)),int(np.sum(fnew[499:]<fold[499:]-1e-12))],
 'vs_old_worst_precision_difference':float((fnew-fold)[499:].min()),
 'vs_paper_above_equal_below':[int(np.sum(fnew[499:]>hat[499:]+1e-12)),int(np.sum(np.abs(fnew[499:]-hat[499:])<=1e-12)),int(np.sum(fnew[499:]<hat[499:]-1e-12))],
 'single_mean':float(rf[rf.seed!='ensemble'].tail_precision.mean()),'single_sd':float(rf[rf.seed!='ensemble'].tail_precision.std(ddof=1)),
 'leave_one_out_min':float(lf.tail_precision.min()),'leave_one_out_max':float(lf.tail_precision.max()),
 'ensemble_max_constraint_violation':float(np.max(lo-fused[a]+fused[b])),
 'zero_evidence_nodes_max_abs_delta':float(np.abs(deltas[:,~con['gate']]).max()) if (~con['gate']).any() else 0.,
 'mean_pairwise_seed_spearman':float(np.mean([spearmanr(values[i],values[j]).statistic for i,j in itertools.combinations(range(5),2)])),
 'note':'shared frozen five-model teacher; seeds measure incremental-training variation, not independent full-pipeline repetitions'}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(11,7.5));red='#C95454';teal='#258D8B';blue='#486CAA'
for s in SEEDS:
    c=cf[(cf.method=='V10.8')&(cf.seed==str(s))];axes[0,0].plot(K,c.precision,color=red,alpha=.18,lw=.8)
axes[0,0].plot(K,fnew,color=red,label='V10.8',lw=2);axes[0,0].plot(K,fold,color=teal,label='V10.1')
axes[0,0].plot(K,hat,color=blue,ls='--',label='HATZFS (paper estimate)');axes[0,0].set(xlim=(500,1000),ylim=(.32,.56),ylabel='Precision',xlabel='TopK RNAs');axes[0,0].legend(fontsize=8)
axes[0,1].plot(K[499:],(fnew-fold)[499:]*100,color=red,label='vs V10.1');axes[0,1].plot(K[499:],(fnew-hat)[499:]*100,color=blue,label='vs HATZFS estimate');axes[0,1].axhline(0,color='grey',lw=.7);axes[0,1].set(xlim=(500,1000),ylabel='Precision difference (pp)',xlabel='TopK RNAs');axes[0,1].legend(fontsize=8)
rr=rf[rf.seed!='ensemble'];axes[1,0].scatter(SEEDS,100*rr.tail_precision,color=red);axes[1,0].axhline(100*summary['old_tail_mean'],color=teal,label='V10.1 ensemble');axes[1,0].set(xticks=SEEDS,ylabel='Mean precision, K=500–1000 (%)',xlabel='Incremental-training seed');axes[1,0].legend(fontsize=8)
axes[1,1].scatter(SEEDS,100*lf.tail_precision,color=red,label='Four students');axes[1,1].axhline(100*summary['tail_mean'],color=red,ls='--',label='All five students');axes[1,1].axhline(100*summary['old_tail_mean'],color=teal,label='V10.1 ensemble');axes[1,1].set(xticks=SEEDS,ylabel='Mean precision, K=500–1000 (%)',xlabel='Omitted seed');axes[1,1].legend(fontsize=8)
for ax,letter in zip(axes.flat,'ABCD'):ax.text(-.12,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=14);ax.grid(alpha=.15)
fig.tight_layout();stem=ROOT/'pic and tab/Figure_V10_8_相对增量监督与控制效果_20261031';fig.savefig(str(stem)+'.png',dpi=400,bbox_inches='tight');fig.savefig(str(stem)+'.svg',bbox_inches='tight');plt.close(fig)
table='|'+'|'.join(rf.columns)+'|\n|'+'|'.join(['---']*len(rf.columns))+'|\n'+'\n'.join('|'+'|'.join(map(str,row))+'|' for row in rf.itertuples(index=False,name=None))
text='# V10.8冻结测试结果\n\n'+table+'\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n\n图注：A为后段Precision曲线，浅色为五个增量学生；B为相对V10.1及论文估读的差；C为共享老师下的五种子增量训练变化；D为去掉一个学生后的融合表现。HATZFS为论文曲线估读参照。图由Python/Matplotlib生成，无AI生成图像。\n'
(OUT/'结果与图注.md').write_text(text,encoding='utf-8')
print(rf.to_string(index=False));print(json.dumps(summary,ensure_ascii=False,indent=2))
