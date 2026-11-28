"""Run only after all five students finish. Evaluation is separate from training."""
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import hashlib, json, sys, time
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'src'))
from rna_controlrank.data import Data
from rna_controlrank.evaluation import load_labels
from rna_controlrank.environment import Simulator

S=R/'results/v20_20261101_five_seeds'
O=R/'results/v20_20261101_comparison'
assert json.loads((S/'preservation_checks.json').read_text())['passed']
O.mkdir(exist_ok=False)
start=time.perf_counter(); seeds=list(range(2026,2031)); ids=np.arange(3164); K=np.arange(1,1001)
data=Data('cpu'); y=load_labels(data); assert y.sum()==941
parts=[np.load(S/f'seed{s}/final_components.npz') for s in seeds]
base=parts[0]['base']; deltas=np.stack([v['correction'] for v in parts]); fused=base+deltas.mean(0)
old12=base+np.mean([np.load(R/f'results/v12_20261101_five_seeds/seed{s}/final_components.npz')['correction'] for s in seeds],axis=0)
old15=base+np.mean([np.load(R/f'results/v15_20261101_five_seeds/seed{s}/final_components.npz')['correction'] for s in seeds],axis=0)
scores=[('V15','ensemble',old15),('V10.1','ensemble',base),('V12','ensemble',old12),('V20','ensemble',fused)]
scores += [('V20',str(s),part['score']) for s,part in zip(seeds,parts)]
curves=[]; metrics=[]
def measure(score,method,seed):
    order=np.lexsort((ids,-score)); hits=np.cumsum(y[order[:1000]])
    curve=pd.DataFrame({'method':method,'seed':str(seed),'top_k':K,'hits':hits,'precision':hits/K,'recall':hits/941,'f1':2*hits/(K+941)})
    row={'method':method,'seed':str(seed),'tail_precision':float((hits[499:]/K[499:]).mean()),
         **{f'hits_{k}':int(hits[k-1]) for k in [100,500,900,1000]},
         **{f'precision_{k}':float(hits[k-1]/k) for k in [100,500,900,1000]}}
    return curve,row,order
for name,seed,score in scores:
    curve,row,order=measure(score,name,seed);curves.append(curve);metrics.append(row)
    if seed=='ensemble':
        rank=data.mapping.iloc[order].copy();rank['rank']=np.arange(1,3165);rank['ranking_score']=score[order]
        rank.to_csv(O/f'{name}_ensemble_ranking.csv',index=False)
cf=pd.concat(curves,ignore_index=True);mf=pd.DataFrame(metrics)
cf.to_csv(O/'curves.csv',index=False);mf.to_csv(O/'metrics.csv',index=False)
leave=[]
for ix,s in enumerate(seeds):
    _,row,_=measure(base+np.delete(deltas,ix,axis=0).mean(0),'V20',f'without_{s}');leave.append(row)
lf=pd.DataFrame(leave);lf.to_csv(O/'leave_one_seed_out.csv',index=False)
paper=pd.read_csv(R/'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
ph=paper[(paper.method=='HATZFS')&(paper.scope=='all')].sort_values('top_k')
hat=np.interp(K,ph.top_k,ph.mean_precision)
def curve(name):return cf[(cf.method==name)&(cf.seed=='ensemble')].precision.to_numpy()
v=curve('V20');v12=curve('V12');v101=curve('V10.1')
def compare(other):
    d=v[499:]-other[499:]
    return {'above_equal_below':[int((d>1e-12).sum()),int((abs(d)<=1e-12).sum()),int((d< -1e-12).sum())],
            'mean_precision_difference_pp':float(d.mean()*100),'worst_difference_pp':float(d.min()*100)}
sim=Simulator(data); controls=[]
for name,seed,score in scores:
    black=np.zeros(3164,bool);calls=0
    for node in np.lexsort((ids,-score)):
        if black[node]:continue
        black,_,done=sim.transition(black,int(node));calls+=1
        if done:break
    assert black.all();controls.append({'method':name,'seed':seed,'actions_to_full_control':calls})
ct=pd.DataFrame(controls);ct.to_csv(O/'all_white_control_results.csv',index=False)
sys.path.insert(0,str(R/'experiments/v18_global_closure_20261101'))
from preflight import GlobalClosure
global_sim=GlobalClosure(data.adjacency);global_rows=[]
for name,seed,score in scores:
    black=np.zeros(3164,bool);count=0
    for node in np.lexsort((ids,-score)):
        if black[node]:continue
        black=global_sim.select(black,int(node));count+=1
        if black.all():break
    assert black.all();global_rows.append({'method':name,'seed':seed,'global_control_actions':count})
global_table=pd.DataFrame(global_rows);global_table.to_csv(O/'global_closure_control_results.csv',index=False)
attention=[]
for seed,part in zip(seeds,parts):
    mask=part['valid'][1:].astype(bool);weights=part['attention_weights'];count=mask.sum(0)
    uniform=mask/np.maximum(count,1);multi=count>1
    for t,label in enumerate(['lncRNA','miRNA','mRNA']):
        pick=multi&(data.true_types==t)
        attention.append({'seed':seed,'rna_type':label,'nodes_with_multiple_legal_backgrounds':int(pick.sum()),
            'mean_max_background_weight':float(weights[:,pick].max(0).mean()),
            'mean_L1_from_uniform':float(np.abs(weights[:,pick]-uniform[:,pick]).sum(0).mean()),
            'invalid_weight_sum':float(np.abs(weights[~mask]).sum())})
at=pd.DataFrame(attention);at.to_csv(O/'attention_diagnostics.csv',index=False)
pd.testing.assert_frame_equal(pd.read_csv(S/'full_pool.csv'),pd.read_csv(R/'results/v20_global_supervision_20261101_bank/full_pool.csv'))
for filename in ['preserved_hashes.json','frozen_sources.json']:
    saved=json.loads((S/filename).read_text());assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==h for k,h in saved.items())
budget=[]
for seed in seeds:
    dest=S/f'seed{seed}';summary=json.loads((dest/'summary.json').read_text());log=pd.read_csv(dest/'training_log.csv')
    assert len(log)==600 and summary['final_loss'] < summary['initial_loss'] and summary['attention_nonzero_gradient_steps']>0
    budget.append({'seed':seed,**summary})
runtime=json.loads((S/'runtime.json').read_text());preflight=json.loads((R/'results/v20_20261101_preflight/runtime.json').read_text())
result={'version':'V20','bank_checks':json.loads((R/'results/v20_global_supervision_20261101_bank/checks.json').read_text()),'tail_precision':float(v[499:].mean()),'vs_V15':compare(curve('V15')),'vs_V12':compare(v12),'vs_V101':compare(v101),'vs_paper_estimate':compare(hat),
 'single_seed_tail_SD_pp':float(100*mf[mf.seed!='ensemble'].tail_precision.std(ddof=1)),
 'leave_one_out_tail_min':float(lf.tail_precision.min()),'leave_one_out_tail_max':float(lf.tail_precision.max()),
 'train_process_seconds':runtime['seconds'],'preflight_seconds':preflight['seconds'],'evaluation_seconds':time.perf_counter()-start,
 'total_optimizer_updates':3000,'new_training_simulations':0,'control_replay_actions':int(ct.actions_to_full_control.sum()),
 'training_pair_occurrences':sum(b['pair_occurrences'] for b in budget),'trainable_parameters':budget[0]['trainable_parameters'],
 'frozen_and_old_results_unchanged':True,'training_targets_equal_new_global_bank':True,
 'pretraining_included_in_timing':False,'evaluation_is_reused_development_benchmark':True,
 'seed_scope':'incremental rankers share old frozen five-model teacher; not five independent full pipelines'}
(O/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(11,7.5)); red='#C95454';teal='#258D8B';blue='#486CAA';gold='#A59565'
ax=axes[0,0]
for seed in seeds:
    ss=cf[(cf.method=='V20')&(cf.seed==str(seed))];ax.plot(K,ss.precision,color=red,alpha=.15,lw=.7)
for name,line,color,style in [('V20',v,red,'-'),('V12',v12,teal,'-'),('V15',curve('V15'),'#9678A8','-'),('V10.1',v101,gold,'-'),('HATZFS (paper estimate)',hat,blue,'--')]:
    ax.plot(K,line,label=name,color=color,ls=style,lw=1.8)
ax.set(xlim=(500,1000),ylim=(.36,.56),xlabel='TopK RNAs',ylabel='Precision');ax.legend(fontsize=8)
ax=axes[0,1]
for label,line,color in [('vs V12',v12,teal),('vs HATZFS estimate',hat,blue)]:
    ax.plot(K[499:],100*(v-line)[499:],label=label,color=color)
ax.axhline(0,color='gray',lw=.7);ax.set(xlabel='TopK RNAs',ylabel='Precision difference (pp)');ax.legend(fontsize=8)
ax=axes[1,0];ss=mf[mf.seed!='ensemble'];ax.scatter(seeds,ss.tail_precision*100,color=red)
ax.axhline(v[499:].mean()*100,color=red,ls='--',label='V20 ensemble');ax.axhline(v12[499:].mean()*100,color=teal,label='V12 ensemble')
ax.set(xticks=seeds,xlabel='Incremental-training seed',ylabel='Mean precision, K=500–1000 (%)');ax.legend(fontsize=8)
ax=axes[1,1];group=at.groupby('rna_type',sort=False).mean(numeric_only=True)
ax.bar(group.index,group.mean_L1_from_uniform,color=['#A994C1','#86BBBA','#92AACA'])
ax.set(ylabel='Mean L1 distance from uniform weights',xlabel='RNA type')
for ax,letter in zip(axes.flat,'ABCD'):
    ax.text(-.12,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=14);ax.grid(axis='y',alpha=.15)
fig.tight_layout();stem=R/'pic and tab/Figure_V20_全图传播监督冻结测试_20261101'
fig.savefig(str(stem)+'.png',dpi=400,bbox_inches='tight');fig.savefig(str(stem)+'.svg',bbox_inches='tight');plt.close(fig)
def md(df):
    return '|'+ '|'.join(df.columns)+'|\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('|'+ '|'.join(map(str,r))+'|' for r in df.itertuples(index=False,name=None))
compact=mf[['method','seed','hits_100','hits_500','hits_900','hits_1000','tail_precision']]
decision='V20未达到整段超过论文HATZFS的目标；旧V12保留，不自动替换正式框架。' if result['vs_paper_estimate']['above_equal_below'][2]>0 else 'V20在当前估读参照下达到全段不低于论文曲线，仍需原始论文数据或统一复现确认精确差值。'
note=['# V20全图传播监督：五种子冻结教师测试','',
 '本轮保留V15评分结构、冻结特征、参考及约束，以全图零强迫闭包和补充的共同合法背景重新生成模拟目标。941名单只用于评价。',
 '',md(compact),'','## 原局部环境全白控制','',md(ct),'','## 新全图闭包环境全白控制','',md(global_table),'',
 f"五种子各600步，共3000步；训练进程{runtime['seconds']:.2f}秒，预检{preflight['seconds']:.2f}秒。只训练{result['trainable_parameters']}参数，不含历史HGT/PPO预训练。模拟题库完全复用；控制评价回放另计。",'',
 '预检确认初始等权、非法背景零权重、零输出恢复旧榜；五种子注意力均参与有效学习。已核对目标与新全图传播库一致、冻结模型和旧实验文件未改变。', '',
 decision,'',
 'HATZFS是保存的论文曲线估读值，非作者原始CSV精确重算。本轮五种子衡量固定预训练基础上的增量模块变化。反复使用的941名单是当前开发评价，不将本轮称为未见数据验证。', '',
 '新建379个共同合法背景，原始模拟观测的负贡献消除。排序目标仍使用结构条件化优势，因此原始收益平局时可以产生非零条件化目标，不将所有非零目标都解释为实测控制胜负。两种控制环境的选点数分别列出；只能在相同环境内比较，不把换规则后的下降当作排序模型提升。', '',
 '图由Python/Matplotlib生成，Times New Roman，PNG400dpi及SVG。A为完整后段精确率，浅红线为五个学生；B为相对V12与论文估读的百分点差；C为种子变化；D为学到的背景权重偏离等权的程度，不直接代表生物解释或可靠度。', '',
 '程序：experiments/v20_20261101；预检、训练和评价分别位于results/v20_20261101_preflight、v20_20261101_five_seeds、v20_20261101_comparison。']
(R/'docs/V20全图传播监督冻结测试结论_20261101.md').write_text('\n'.join(note),encoding='utf-8')
print(compact.to_string(index=False));print(ct.to_string(index=False));print(json.dumps(result,indent=2,ensure_ascii=False))
