"""Compare five-seed trained models; excludes all type-specific postprocessing."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=ROOT/'results/unified_rankers_20261031_comparison';OUT.mkdir(exist_ok=False)
names=['AB','V5','V7','V8'];seeds=list(range(2026,2031));ks=[100,500,900,1000]
tables={};scores={};rows=[];curves=[];gate_rows=[];coverage_rows=[];continuation_rows=[]
def metric_records(name,replicate,order,y,types):
 result=[]
 for scope,cap in [('all',1000),('lncrna',200),('mirna',50),('mrna',700)]:
  subset=order if scope=='all' else order[types[order]==scope]
  denominator=int(y.sum()) if scope=='all' else int(y[types==scope].sum())
  for k,h in enumerate(np.cumsum(y[subset[:cap]]),1):
   result.append({'method':name,'replicate':replicate,'scope':scope,'top_k':k,
      'hits':int(h),'precision':h/k,'recall':h/denominator,'f1':2*h/(k+denominator)})
 return result

for name in names:
 values=[]
 for seed in seeds:
  if name=='AB':path=ROOT/f'results/rankings/seed{seed}.csv'
  else:
   suffix='three_seeds' if seed<2029 else 'extra_two_seeds'
   path=ROOT/f'results/{name.lower()}_20261031_{suffix}/seed{seed}/rna_ranking.csv'
  f=pd.read_csv(path).sort_values('compact_id');tables[(name,seed)]=f
  assert len(f)==3164 and np.array_equal(f.compact_id,np.arange(3164))
  values.append(f.ranking_score.to_numpy())
  if name in ['V7','V8']:
   logs=[json.loads(v) for v in (path.parent/'training_log.jsonl').read_text().splitlines()]
   for log in logs:
    u=log['update'];gate_rows.append({'method':name,'seed':seed,'cycle':log['cycle'],
       **{k:u[k] for k in ['structure_weight','lncrna_structure_weight','mirna_structure_weight','mrna_structure_weight','hop0_weight','hop1_weight','hop2_weight']},
       'global_reference_KL':u.get('global_reference_KL',np.nan)})
   c=json.loads((path.parent/'background_contexts.json').read_text())
   for record in c['contexts']:coverage_rows.append({'method':name,'seed':seed,'context':record['name'],'coverage':record['controlled']/3164})
   same=var=total=0
   for log in logs:
    for context in log['contexts']:
     for result in context['results']:
      delta=[case['delta'] for case in result['cases']];total+=1
      same+=int(all(value==result['gain1'] for value in delta));var+=int(len(set(delta))>1)
   continuation_rows.append({'method':name,'seed':seed,'candidates':total,
      'equal_to_immediate_fraction':same/total,'continuation_dependent_fraction':var/total})
 scores[name]=np.stack(values)

y=tables[('AB',2026)].known_label_evaluation_only.to_numpy();types=tables[('AB',2026)].rna_type.to_numpy();ids=np.arange(len(y))
assert y.sum()==941
for name in names:
 for seed,row in zip(seeds,scores[name]):
  assert np.array_equal(y,tables[(name,seed)].known_label_evaluation_only.to_numpy())
  order=np.lexsort((ids,-row));records=metric_records(name,seed,order,y,types)
  for r in records:
   if (r['scope']=='all' and r['top_k'] in ks) or (r['scope']!='all' and r['top_k']=={'lncrna':200,'mirna':50,'mrna':700}[r['scope']]):rows.append(r)
  curves.extend(records)

single=pd.DataFrame(rows);single.to_csv(OUT/'single_seed_metrics.csv',index=False,encoding='utf-8-sig')
summary=single.groupby(['method','scope','top_k'])[['hits','precision','recall','f1']].agg(['mean','std'])
summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
summary.to_csv(OUT/'single_seed_mean_sd.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(curves).to_csv(OUT/'single_seed_curves.csv',index=False,encoding='utf-8-sig')

ensemble=[]
for name,values in scores.items():
 percentiles=[]
 for row in values:
  order=np.lexsort((ids,-row));v=np.empty(len(ids));v[order]=np.linspace(1,0,len(ids));percentiles.append(v)
 for rule,value in [('mean_percentile',np.mean(percentiles,axis=0)),('mean_score',values.mean(0))]:
  order=np.lexsort((ids,-value))
  ensemble.extend(metric_records(name,rule,order,y,types))
  f=tables[(name,2026)].iloc[order][['compact_id','raw_global_id','rna_type','rna_name']].copy()
  f.insert(0,'rank',np.arange(1,len(ids)+1));f['score']=value[order];f['known_label_evaluation_only']=y[order]
  f.to_csv(OUT/f'{name}_{rule}_ranking.csv',index=False,encoding='utf-8-sig')
e=pd.DataFrame(ensemble);e.to_csv(OUT/'ensemble_curves.csv',index=False,encoding='utf-8-sig')
em=e[((e.scope=='all')&e.top_k.isin(ks))|((e.scope!='all')&e.apply(lambda r:r.top_k=={'lncrna':200,'mirna':50,'mrna':700}.get(r.scope,-1),axis=1))]
em.to_csv(OUT/'ensemble_metrics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(gate_rows).to_csv(OUT/'learned_gates.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(coverage_rows).to_csv(OUT/'training_coverage.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(continuation_rows).to_csv(OUT/'continuation_interaction_diagnostics.csv',index=False,encoding='utf-8-sig')

paper=pd.read_csv(ROOT/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BAC5CA','text.color':'#233541',
 'pdf.fonttype':42,'svg.fonttype':'none'})
colors={'AB':'#B69CBA','V5':'#A6B9C3','V7':'#D29157','V8':'#C95454','HATZFS':'#258D8B','RDDriver':'#486CAA'}
fig,axes=plt.subplots(2,2,figsize=(12.8,8.6));fig.subplots_adjust(top=.88,hspace=.5,wspace=.35)
ax=axes[0,0]
for name in names:
 d=e[(e.method==name)&(e.replicate=='mean_percentile')&(e.scope=='all')]
 ax.plot(d.top_k,d.precision,color=colors[name],lw=2,label=name)
for name in ['HATZFS','RDDriver']:
 d=paper[(paper.method==name)&(paper.scope=='all')]
 ax.plot(d.top_k,d.mean_precision,color=colors[name],ls='--',lw=1.5,label=name)
ax.set(xlim=(1,1000),ylim=(0,1),xlabel='TopK RNAs',ylabel='Precision');ax.set_xticks([100,250,500,750,1000])
ax.set_title('Five-model ensemble precision',loc='left',fontweight='bold');ax.grid(color='#E9EEF2',lw=.6)
ax=axes[0,1]
for j,name in enumerate(names):
 d=single[(single.method==name)&(single.scope=='all')&(single.top_k==1000)].sort_values('replicate')
 ax.scatter(j+np.linspace(-.1,.1,5),d.precision,color=colors[name],s=29,zorder=3)
 ax.plot([j-.17,j+.17],[d.precision.mean()]*2,color='#233541',lw=2)
ax.set_xticks(range(4),names);ax.set_ylim(0,1);ax.set_ylabel('Single-model precision at Top1000')
ax.set_title('Five separate training seeds',loc='left',fontweight='bold');ax.grid(axis='y',color='#E9EEF2',lw=.6)
ax=axes[1,0]
c=pd.DataFrame(coverage_rows)
for j,name in enumerate(['V7','V8']):
 d=c[c.method==name];ax.scatter(np.full(len(d),j)+np.linspace(-.1,.1,len(d)),d.coverage,s=18,color=colors[name],alpha=.65)
ax.set_xticks([0,1],['V7 original backgrounds','V8 coverage backgrounds']);ax.set_ylim(-.02,1)
ax.set_ylabel('Fraction of controlled nodes');ax.set_title('Reachable training backgrounds',loc='left',fontweight='bold');ax.grid(axis='y',color='#E9EEF2',lw=.6)
ax=axes[1,1];g=pd.DataFrame(gate_rows);last=g[g.cycle==30]
for j,t in enumerate(['lncrna','mirna','mrna']):
 for offset,name in [(-.12,'V7'),(.12,'V8')]:
  vals=last[last.method==name][t+'_structure_weight']
  ax.scatter(j+offset+np.linspace(-.035,.035,len(vals)),vals,color=colors[name],s=24)
  ax.plot([j+offset-.06,j+offset+.06],[vals.mean()]*2,color='#233541',lw=1.3)
ax.set_xticks(range(3),['lncRNA','miRNA','mRNA']);ax.set_ylim(0,1);ax.set_ylabel('Learned structural gate weight')
ax.set_title('Learned fusion at the final cycle',loc='left',fontweight='bold');ax.grid(axis='y',color='#E9EEF2',lw=.6)
for letter,ax in zip('ABCD',axes.ravel()):ax.text(-.16,1.08,letter,transform=ax.transAxes,fontsize=18,fontweight='bold')
fig.legend(handles=[Line2D([0],[0],color=value,lw=2,ls='--' if name in ['HATZFS','RDDriver'] else '-',label=name) for name,value in colors.items()],
 loc='upper center',ncol=6,frameon=False,bbox_to_anchor=(.5,.98))
stem=ROOT/'pic and tab/Figure_V7_V8_统一训练模型与机制检查_20261031'
for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=400,bbox_inches='tight',pad_inches=.2)
plt.close(fig)

text=['# 统一训练模型V7与V8结果','',
 '本报告不包含mRNA专属谱拼分、类型名次槽位校准或按TopK切换规则。A/B与原网络保持不变；新排序器、门控及评分头通过训练更新。每版均完成2026—2030五个种子，各30周期，固定最后10周期平均。',
 '', '## 五模型等权百分位融合',
 '该规则是先将每模型得分转为全图排名百分位，再等权平均产生单一榜单。另完整提供原始分数平均版。两者不是单模型指标的平均，集成结果不虚构五次独立测试或标准差。',
 '|方法|Top100命中|Top500命中|Top900命中|Top1000命中|mRNA Top700命中|',
 '|---|---:|---:|---:|---:|---:|']
for name in names:
 d=em[(em.method==name)&(em.replicate=='mean_percentile')]
 vals=[int(d[(d.scope=='all')&(d.top_k==k)].hits.iloc[0]) for k in ks]
 m=int(d[d.scope=='mrna'].hits.iloc[0]);text.append('|'+name+'|'+'|'.join(map(str,vals+[m]))+'|')
text+=['','## 单模型五种子平均命中','|方法|Top100|Top500|Top900|Top1000|','|---|---:|---:|---:|---:|']
for name in names:
 d=summary[(summary.method==name)&(summary.scope=='all')].set_index('top_k')
 text.append('|'+name+'|'+'|'.join(f'{d.loc[k,"hits_mean"]:.1f}' for k in ks)+'|')
text+=['','## 机制与结果的区分',
 'V7引入统一可训练的0/1/2跳投影、全图谱特征投影及类型条件门控；这不是完整GraphGPS，谱编码和多尺度融合已有先例。检查已确认新参数更新、结构输入影响输出，但它们单独带来的收益仍需机制验证。',
 'V8在V7基础上改用约0/25/50/75/90%覆盖的合法控制背景，并对完整节点分布施加自适应参考KL正则。该KL是软约束，目标0.03不代表实际每一步必然满足。原V7的头部条件KL无法惩罚所有外部节点挤入头部，新约束覆盖完整归一化空间。',
 'V7五模型百分位融合的mRNA Top700命中247，高于原AB的218；总体Top1000由395升到413。但仍低于原图HATZFS约436。V8保留了更好的单模型前端，却未带来更高的整体集成表现，因此不能因机制更复杂就宣称更优。',
 '新监督背景增加了续程交互，但更好的控制代理任务不必然转化为更好的已知标志物排序。后续应优先检查监督目标与生物任务的对应关系，而不是继续按表现差的RNA类型增加专属评分。',
 '', '## 图注',
 'A为五模型百分位评分融合的总体Precision，HATZFS/RDDriver虚线来自原图数字化估读。B为五次独立训练的Top1000 Precision，横线为均值，与A集成值不同。C为全部五种子的实际可达背景覆盖。D为最后周期各类型的结构门控均值，每点对应一个种子；门控值不能单独证明生物学因果或模块性能贡献。',
 '图由Python/Matplotlib生成，Times New Roman，无整体总标题和底部说明长段。原图、原模型及所有候选结果保留。',
 '', '## 下一步',
 '将V7视为有真实训练收益的候选，V8保留为监督覆盖和稳定性探索。尚未达到全面超越论文目标，不替换正式AB框架。下一步先量化控制模拟目标与RNA排序之间的错配，再决定训练目标或验证设计；不回到mRNA手工拼分。',
 '', '方法参考：Jumping Knowledge Networks https://proceedings.mlr.press/v80/xu18c.html ；GraphGPS https://papers.nips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html 。']
(OUT/'结果与图注.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
write={'model_families':names,'seeds':seeds,'single_model_runs_per_family':5,'ensemble_rankings_per_rule':1,
 'manual_type_spectral_fusion':False,'no_model_changes_by_reporting':True,'no_new_training_in_report':True,
 'primary_fusion':'mean_percentile, identical across all model families','secondary_fusion':'mean raw score, all reported'}
(OUT/'report_protocol.json').write_text(json.dumps(write,ensure_ascii=False,indent=2),encoding='utf-8')
print(em[(em.replicate=='mean_percentile')&(em.scope=='all')].pivot(index='method',columns='top_k',values='hits').to_string())
print(OUT/'结果与图注.md')
