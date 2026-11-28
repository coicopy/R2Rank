"""Plot and explain the fixed three-seed V5 pilot; no training or selection."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

CALIBRATED='--type-calibration' in sys.argv
OUT=ROOT/('results/v51_20261031_reference_type_calibration' if CALIBRATED else 'results/v5_20261031_three_seeds')
curve=pd.read_csv(OUT/'curves_per_seed.csv')
metrics=pd.read_csv(OUT/'metrics_mean_sd.csv')
paired=pd.read_csv(OUT/'paired_hit_changes.csv')
paper=pd.read_csv(ROOT/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
tail=pd.read_csv(OUT/'mean_precision_Top500_1000.csv')
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BAC5CA',
 'text.color':'#233541','axes.labelcolor':'#233541','pdf.fonttype':42,'svg.fonttype':'none'})
colors={'V5':'#C95454','V45_AB':'#B69CBA','HATZFS':'#258D8B','RDDriver':'#486CAA'}
names={'V5':'R2Rank V5','V45_AB':'R2Rank AB','HATZFS':'HATZFS','RDDriver':'RDDriver'}
if CALIBRATED:names['V5']='R2Rank V5-TC'
fig,axes=plt.subplots(2,2,figsize=(12.8,8.7),gridspec_kw={'height_ratios':[1,1]})
fig.subplots_adjust(top=.88,bottom=.12,hspace=.58,wspace=.35)
ax=axes[0,0]
for method in ['V45_AB','V5']:
 d=curve[(curve.method==method)&(curve.scope=='all')].groupby('top_k').precision.agg(['mean','std'])
 ax.plot(d.index,d['mean'],color=colors[method],lw=2.2)
 ax.fill_between(d.index,np.maximum(0,d['mean']-d['std']),np.minimum(1,d['mean']+d['std']),color=colors[method],alpha=.1,lw=0)
for method in ['HATZFS','RDDriver']:
 d=paper[(paper.method==method)&(paper.scope=='all')].sort_values('top_k')
 ax.plot(d.top_k,d.mean_precision,color=colors[method],ls='--',lw=1.6)
ax.set(xlim=(1,1000),ylim=(0,1),xlabel='TopK RNAs',ylabel='Precision')
ax.set_xticks([100,250,500,750,1000]);ax.grid(color='#E9EEF2',lw=.6)
ax.set_title('Overall ranking precision',loc='left',fontweight='bold')

ax=axes[0,1];ks=[100,500,900,1000]
for j,k in enumerate(ks):
 d=paired[paired.top_k==k].sort_values('seed')
 ax.scatter(j+np.linspace(-.10,.10,len(d)),d.delta_hits,color=colors['V5'],s=29,zorder=3)
 ax.plot([j-.18,j+.18],[d.delta_hits.mean()]*2,color='#233541',lw=2)
ax.axhline(0,color='#9CAAB0',lw=.9)
ax.set_xticks(range(4),[f'Top{k}' for k in ks]);ax.set_ylabel('Change in known-reference hits')
ax.set_title('Paired changes across three seeds',loc='left',fontweight='bold')
ax.grid(axis='y',color='#E9EEF2',lw=.6)

ax=axes[1,0];cols=[('lncrna',10),('lncrna',50),('lncrna',200),('mirna',10),('mirna',30),('mirna',50),('mrna',200),('mrna',500),('mrna',700)]
methods=['V5','V45_AB','HATZFS','RDDriver'];matrix=[]
for method in methods:
 values=[]
 for scope,k in cols:
  if method in ['V5','V45_AB']:
   value=curve[(curve.method==method)&(curve.scope==scope)&(curve.top_k==k)].precision.mean()
  else:
   d=paper[(paper.method==method)&(paper.scope==scope)].sort_values('top_k')
   value=np.interp(k,d.top_k,d.mean_precision)
  values.append(value)
 matrix.append(values)
pastel=LinearSegmentedColormap.from_list('rna_pastel',['#F7FAFB','#CDE3E5','#A9C4D4','#B7A6CE','#8876A3'])
im=ax.imshow(matrix,vmin=0,vmax=1,cmap=pastel,aspect='auto')
for i in range(4):
 for j in range(9):ax.text(j,i,f'{matrix[i][j]:.2f}',ha='center',va='center',fontsize=9,color='#233541',fontweight='bold' if i==0 else 'normal')
for boundary in [2.5,5.5]:ax.axvline(boundary,color='white',lw=2.5)
ax.set_yticks(range(4),[names[m] for m in methods],fontsize=10)
ax.set_xticks(range(9),[k for _,k in cols],fontsize=9);ax.tick_params(length=0)
ax.add_patch(Rectangle((-.48,-.48),8.96,.96,fill=False,ec=colors['V5'],lw=1.6,clip_on=False))
for j,t in enumerate(['lncRNA','miRNA','mRNA']):ax.text((j*3+1.5)/9,-.26,t,transform=ax.transAxes,ha='center',va='center')
ax.set_title('Type-specific precision',loc='left',fontweight='bold',pad=14)
fig.colorbar(im,ax=ax,fraction=.035,pad=.02)

ax=axes[1,1];end_labels=[]
for seed in sorted(tail.seed.unique()):
 d=tail[tail.seed==seed].set_index('method')
 y=[d.loc['V45_AB','precision'],d.loc['V5','precision']]
 ax.plot([0,1],y,color='#B7C3C8',lw=1,zorder=1)
 ax.scatter([0,1],y,c=[colors['V45_AB'],colors['V5']],s=38,zorder=2)
 end_labels.append((y[1],seed))
previous=-float('inf')
for y,seed in sorted(end_labels):
 label_y=max(y,previous+.018);previous=label_y
 ax.annotate(str(seed),xy=(1,y),xytext=(1.15,label_y),fontsize=9,va='center',
   arrowprops={'arrowstyle':'-','color':'#B7C3C8','lw':.6})
ax.set_xlim(-.2,1.5);ax.set_ylim(0,max(.5,previous+.04))
ax.set_xticks([0,1],['R2Rank AB',names['V5']]);ax.set_ylabel('Mean precision over K = 500 to 1000')
ax.set_title('Ranking performance in the tail',loc='left',fontweight='bold')
ax.grid(axis='y',color='#E9EEF2',lw=.6)
for letter,ax in zip('ABCD',axes.ravel()):ax.text(-.16,1.09,letter,transform=ax.transAxes,fontsize=19,fontweight='bold')
fig.legend(handles=[Line2D([0],[0],label=names[m],color=colors[m],lw=2,ls='--' if m in ['HATZFS','RDDriver'] else '-') for m in colors],
 loc='upper center',bbox_to_anchor=(.5,.98),ncol=4,frameon=False)
stem=ROOT/('pic and tab/Figure_V51_类型校准三种子性能比较_20261031' if CALIBRATED else 'pic and tab/Figure_V5_第一轮三种子性能比较_20261031')
for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=400,bbox_inches='tight',pad_inches=.2)
plt.close(fig)

lines=['# V5第一轮固定预算三种子实验','',
 '本轮只修改排序器及其模拟排序损失，原3164节点网络、零强迫环境、A/B及其HGT特征、22候选、最多五背景、三组两步续程保持不变。',
 '取消修正幅度上限，加入可学习参考系数和类型偏移；以类型组合均衡的同类型及跨类型排序损失训练R，使用弱教师KL保留参考信息。最终类型概率质量可变化，不再被强制保持三类各1/3。',
 '','## 训练与选择',
 '种子2026/2027/2028，每种子30周期，每周期每背景4次优化；固定最后10周期平均，全部训练完成后才读取941已知名单。没有根据命中数选择周期、种子或融合权重，没有改变原有结果。',
 '本轮网络与已知名单已经在前期研究中反复观察过，因此属于探索性改进；三个随机种子用于判断训练起点敏感性，不构成独立外部验证。',
 '','## 总体结果',
 '|TopK|原AB平均命中|V5平均命中|平均增减|V5精确率|','|---|---:|---:|---:|---:|']
if CALIBRATED:
 lines[0]='# V5-TC类型校准三种子实验'
 lines.insert(2,'本版使用已训练V5的类内顺序，将其映射到A/B基础榜的同类型全局名次槽位。所有TopK的类型数量保持A/B基础榜分布，但具体RNA身份可以变化；这是一项额外的分数校准约束，不是新学得的跨类型分配。没有增加训练、引入标签或手动指定某个TopK的配额。原始V5结果完整保留。')
 lines.insert(5,'上述为V5训练阶段的评分设计；V5-TC在导出时再按参考名次槽位校准，最终每个TopK的类型数量固定为A/B基础榜的分布。')
for k in ks:
 d=metrics[(metrics.scope=='all')&(metrics.top_k==k)].set_index('method')
 old=d.loc['V45_AB','hits_mean'];new=d.loc['V5','hits_mean']
 lines.append(f'|{k}|{old:.2f}|{new:.2f}|{new-old:+.2f}|{new/k:.2%}|')
lines+=['','## 逐种子增减','|种子|Top100|Top500|Top900|Top1000|','|---|---:|---:|---:|---:|']
for seed,d in paired.groupby('seed'):
 values=d.set_index('top_k').delta_hits
 lines.append('|'+str(seed)+'|'+'|'.join(f'{values[k]:+d}' for k in ks)+'|')
lines+=['','## 图注',
 'A：总体Precision，AB与V5为同三个种子均值±1样本标准差；HATZFS/RDDriver虚线为原文图2估读的描述性参照。B：各TopK的逐种子命中变化，横线表示三种子平均。C：三类RNA在固定类型内截点的Precision，文献行仍为估读值。D：K=500至1000所有501个截点的平均Precision，每条连线对应同一个种子。',
 '所有图片由Python/Matplotlib绘制，Times New Roman；图片来源、线型和统计范围由本文件说明，图面不增加说明长段。',
 '','## 解释边界',
 '解除评分限制是否提高了命中，需要以表中实际结果判断。控制模拟的额外覆盖贡献不等于癌症关联标签；即使控制排序损失下降，也可能没有改善标志物排序。论文估读值不是同一协议下的基线复跑结果，不能将近似差距当作精确显著性结论。']
(OUT/'实验说明与结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'figure':str(stem)+'.png','report':str(OUT/'实验说明与结果.md'),
 'paired_mean_hit_changes':paired.groupby('top_k').delta_hits.mean().to_dict()},ensure_ascii=False))
