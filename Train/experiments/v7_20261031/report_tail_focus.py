"""Late-ranking comparison with fixed five-model percentile aggregation."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=ROOT/'results/v9_20261031_tail_comparison';OUT.mkdir(exist_ok=False)
names=['AB','V7','V8','V9'];seeds=list(range(2026,2031));ids=np.arange(3164)
scores={};tables={};rows=[];curves=[];loo=[];tail=[];single=[]
paper=pd.read_csv(ROOT/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
hp=paper[(paper.method=='HATZFS')&(paper.scope=='all')].sort_values('top_k')
K=np.arange(500,1001);reference=np.interp(K,hp.top_k,hp.mean_precision)
for name in names:
 values=[]
 for seed in seeds:
  if name=='AB':p=ROOT/f'results/rankings/seed{seed}.csv'
  elif name=='V9':p=ROOT/f'results/v9_20261031_five_seeds/seed{seed}/rna_ranking.csv'
  else:
   suffix='three_seeds' if seed<2029 else 'extra_two_seeds'
   p=ROOT/f'results/{name.lower()}_20261031_{suffix}/seed{seed}/rna_ranking.csv'
  f=pd.read_csv(p).sort_values('compact_id');tables[(name,seed)]=f
  v=f.ranking_score.to_numpy();order=np.lexsort((ids,-v));r=np.empty(3164);r[order]=np.linspace(1,0,3164);values.append(r)
 scores[name]=np.stack(values)
y=tables[('AB',2026)].known_label_evaluation_only.to_numpy();types=tables[('AB',2026)].rna_type.to_numpy()
assert y.sum()==941
for name,values in scores.items():
 for seed,v in zip(seeds,values):
  order=np.lexsort((ids,-v));h=np.cumsum(y[order[:1000]])
  single.append({'method':name,'seed':seed,'precision_mean_500_1000':float(np.mean(h[499:]/K)),
   **{f'hits_{k}':int(h[k-1]) for k in [100,500,900,1000]}})
 score=values.mean(0);order=np.lexsort((ids,-score))
 table=tables[(name,2026)].iloc[order][['compact_id','raw_global_id','rna_type','rna_name']].copy()
 table.insert(0,'rank',np.arange(1,3165));table['score']=score[order];table['known_label_evaluation_only']=y[order]
 table.to_csv(OUT/f'{name}_five_model_ranking.csv',index=False,encoding='utf-8-sig')
 for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
  subset=order if scope=='all' else order[types[order]==scope]
  denom=941 if scope=='all' else int(y[types==scope].sum())
  for k,h in enumerate(np.cumsum(y[subset[:cap]]),1):
   r={'method':name,'scope':scope,'top_k':k,'hits':int(h),'precision':h/k,'recall':h/denom,'f1':2*h/(k+denom)}
   curves.append(r)
   if (scope=='all' and k in [100,500,900,1000]) or k==cap:rows.append(r)
 h=np.cumsum(y[order[:1000]]);difference=h[499:]/K-reference
 tail.append({'method':name,'precision_mean_500_1000':float(np.mean(h[499:]/K)),
  'paper_precision_mean_estimate':float(reference.mean()),'mean_difference_pp':float(100*difference.mean()),
  'cutoffs_above_paper':int((difference>1e-12).sum()),'cutoffs_tied_paper':int((abs(difference)<=1e-12).sum()),
  'cutoffs_total':501,'minimum_difference_pp':float(100*difference.min())})
 for j,seed in enumerate(seeds):
  reduced=np.delete(values,j,axis=0).mean(0);o=np.lexsort((ids,-reduced));h=np.cumsum(y[o[:1000]])
  loo.append({'method':name,'excluded_seed':seed,'n_models':4,'precision_mean_500_1000':float(np.mean(h[499:]/K)),
    'paper_difference_pp':float(100*np.mean(h[499:]/K-reference)),'hits_1000':int(h[-1])})
df=pd.DataFrame(curves);metrics=pd.DataFrame(rows);tail=pd.DataFrame(tail);loo=pd.DataFrame(loo)
for filename,frame in [('curves.csv',df),('metrics.csv',metrics),('tail_summary.csv',tail),('leave_one_seed_out.csv',loo),('single_seed_summary.csv',pd.DataFrame(single))]:frame.to_csv(OUT/filename,index=False,encoding='utf-8-sig')
write={'primary_interval':[500,1000],'cutoffs':501,'primary_aggregation':'equal mean of five model rank percentiles',
 'stability_meaning':'both curve coverage and four-model leave-one-seed-out sensitivity are reported separately',
 'LOO_not_independent_validation':True,'no_type_specific_postprocessing':True,
 'cumulative_cutoffs_not_independent_samples':True,'no_t_tests_over_TopK_positions':True,
 'paper_baselines':'digitized estimates, not exact outputs under current local protocol'}
(OUT/'protocol.json').write_text(json.dumps(write,ensure_ascii=False,indent=2),encoding='utf-8')

plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BAC5CA','pdf.fonttype':42,'svg.fonttype':'none'})
colors={'AB':'#B69CBA','V7':'#D29157','V8':'#9C8A56','V9':'#C95454','HATZFS':'#258D8B','RDDriver':'#486CAA'}
fig,axes=plt.subplots(1,2,figsize=(12.5,4.7));fig.subplots_adjust(wspace=.35,top=.78,bottom=.18)
for name in names:
 d=df[(df.method==name)&(df.scope=='all')&df.top_k.between(500,1000)]
 axes[0].plot(d.top_k,d.precision,color=colors[name],lw=2,label=name)
for name in ['HATZFS','RDDriver']:
 d=paper[(paper.method==name)&(paper.scope=='all')&paper.top_k.between(500,1000)]
 axes[0].plot(d.top_k,d.mean_precision,color=colors[name],ls='--',lw=1.5,label=name)
axes[0].set(xlim=(500,1000),ylim=(0,.65),xlabel='TopK RNAs',ylabel='Precision')
axes[0].set_title('Late-ranking performance',loc='left',fontweight='bold');axes[0].grid(color='#E9EEF2',lw=.6)
for j,name in enumerate(names):
 d=loo[loo.method==name]
 axes[1].scatter(j+np.linspace(-.08,.08,5),d.paper_difference_pp,color=colors[name],s=22)
 value=float(tail[tail.method==name].mean_difference_pp.iloc[0])
 axes[1].scatter([j],[value],color=colors[name],marker='*',s=140,edgecolor='#233541',lw=.5,zorder=4)
axes[1].axhline(0,color='#84979F',ls='--',lw=.8);axes[1].set_xticks(range(4),names)
axes[1].set_ylabel('Mean precision difference vs HATZFS (pp)')
axes[1].set_title('Sensitivity to ensemble composition',loc='left',fontweight='bold');axes[1].grid(axis='y',color='#E9EEF2',lw=.6)
for letter,ax in zip('AB',axes):ax.text(-.15,1.1,letter,transform=ax.transAxes,fontsize=18,fontweight='bold')
fig.legend(ncol=6,loc='upper center',bbox_to_anchor=(.5,.98),frameon=False)
stem=ROOT/'pic and tab/Figure_V9_后段性能与种子敏感性_20261031'
for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=400,bbox_inches='tight',pad_inches=.2)
plt.close(fig)
lines=['# V9后段性能检查','',
 '目标调整为总体Top500—1000后段的表现，前段仍报告。V9只使用网络节点数量修正跨类型参考的零假设，校准从训练开始参与参考蒸馏、候选采样和评分，不是事后给某类RNA加分。全类型同公式，未使用已知阳性类别数量。',
 '', '## 五模型融合命中', '|模型|Top100|Top500|Top900|Top1000|','|---|---:|---:|---:|---:|']
for name in names:
 d=metrics[(metrics.method==name)&(metrics.scope=='all')].set_index('top_k')
 lines.append('|'+name+'|'+'|'.join(str(int(d.loc[k,'hits'])) for k in [100,500,900,1000])+'|')
lines+=['','## 整段Precision','|模型|Top500至1000平均Precision|原文曲线平均估计|差值 百分点|高于原图截点数|','|---|---:|---:|---:|---:|']
for row in tail.itertuples():lines.append(f'|{row.method}|{row.precision_mean_500_1000:.2%}|{row.paper_precision_mean_estimate:.2%}|{row.mean_difference_pp:+.2f}|{row.cutoffs_above_paper}/501|')
lines+=['','## 图注',
 'A：固定五模型等权排名百分位融合，在Top500—1000范围内的Precision。文献HATZFS/RDDriver虚线为原图估读。B：星号为全部五模型融合的整段平均Precision与HATZFS文献估计之差，圆点为每次去掉一个种子后的四模型结果。四模型圆点相互重叠，不是五个独立验证集，不用于独立样本t检验。',
 '图由Python/Matplotlib绘制，Times New Roman。原模型、原榜单和旧图均保留。',
 '', '## 解释',
 '均匀节点零假设在数学上消除了无偏好时的类别规模差异，但这不意味着它必然适合疾病相关性排序；评价结果应与该假设是否有用分开讨论。节点数先验不是已知阳性率。无论结果如何，不按941名单再调整各类型先验。',
 '后段曲线和去种子敏感性是两个不同问题。累计TopK截点彼此相关，不能把501个点当作501次独立实验。以上仍属于已观察基准上的开发性实验，文献参照不是同网络复跑对照。']
(OUT/'结果与图注.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(metrics[metrics.scope=='all'].pivot(index='method',columns='top_k',values='hits').to_string())
print(tail.to_json(orient='records'))
