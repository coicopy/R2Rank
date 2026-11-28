"""Audit full-pool budget, objective, constraints, preserved outputs and report."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2];S=R/'results/v108_20261031_five_seeds';O=R/'results/v108_20261031_comparison'
con=np.load(S/'ordinal_constraints.npz');old=np.load(R/'results/v107_20261031_five_seeds/ordinal_constraints.npz')
for k in con.files:np.testing.assert_array_equal(con[k],old[k])
labels=np.array(json.loads((S/'evidence_components.json').read_text())['labels']);oldlabels=np.array(json.loads((R/'results/v107_20261031_five_seeds/evidence_components.json').read_text())['labels']);np.testing.assert_array_equal(labels,oldlabels)
pool=pd.read_csv(S/'full_pool.csv');targets=pd.read_csv(S/'reliability_targets.csv');joined=pool.merge(targets,on=['panel','first','second'],validate='one_to_one');np.testing.assert_allclose(joined.target,joined.new_e,atol=1e-12)
assert len(pool)==10673
scale=con['base'].std();i=pool['first'].to_numpy();j=pool['second'].to_numpy();e=pool.target.to_numpy();w=pool.coefficient.to_numpy()
def objective(delta):
    z=delta/scale;res=z[i]-z[j]-e
    return float(np.sum(w*np.where(abs(res)<=1,.5*res**2,abs(res)-.5))+.001*np.mean(z*z))
group=[];budgets=[];fit=[];deltas=[]
for version in ['v107','v108']:
    values=[]
    for seed in range(2026,2031):
        c=np.load(R/f'results/{version}_20261031_five_seeds/seed{seed}/final_components.npz');values.append(c['correction'])
        fit.append({'method':version,'seed':str(seed),'exported_global_objective':objective(c['correction'])})
        if version=='v108':
            deltas.append(c['correction']);summary=json.loads((S/f'seed{seed}/summary.json').read_text());log=pd.read_csv(S/f'seed{seed}/training_log.csv')
            assert len(log)==600 and log.optimizer_step.to_list()==list(range(1,601)) and (log.pair_occurrences==10673).all()
            assert int(log.pair_occurrences.sum())==6403800
            budgets.append({'seed':seed,'updates':len(log),'pair_occurrences':int(log.pair_occurrences.sum()),'loop_and_export_seconds':summary['seconds'],
              'first_global_loss_before_update':float(log.loss.iloc[0]),'last_global_loss_before_update':float(log.loss.iloc[-1])})
            for g in np.unique(labels[con['gate']]):
                m=con['gate']&(labels==g);mean=float(c['correction'][m].mean());assert abs(mean)<1e-10
                group.append({'seed':str(seed),'group':int(g),'mean_delta':mean})
            assert not np.count_nonzero(c['correction'][~con['gate']])
    fit.append({'method':version,'seed':'ensemble','exported_global_objective':objective(np.mean(values,axis=0))})
for g in np.unique(labels[con['gate']]):
    d=np.mean(deltas,axis=0);mean=float(d[con['gate']&(labels==g)].mean());assert abs(mean)<1e-10;group.append({'seed':'ensemble','group':int(g),'mean_delta':mean})
pd.DataFrame(group).to_csv(O/'all_group_means.csv',index=False);pd.DataFrame(budgets).to_csv(O/'per_seed_time_and_comparisons.csv',index=False);pd.DataFrame(fit).to_csv(O/'global_objective_comparison.csv',index=False)
before=json.loads((R/'experiments/v108_20261031/old_v107_hashes_before_training.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in before.items())
checks={'passed':True,'old_V107_files_unchanged':len(before),'original_core_files':json.loads((S/'preservation_checks.json').read_text()),
 'global_loss_and_gradient_equivalence':json.loads((R/'results/v108_20261031_preflight/global_loss_gradient_equivalence.json').read_text()),
 'max_group_mean_abs':max(abs(x['mean_delta']) for x in group),'same_53_components_and_2355_bounds':True,
 'pair_occurrences_five_seeds':sum(x['pair_occurrences'] for x in budgets),'new_data_or_metric_weights':False}
(O/'final_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
m=pd.read_csv(O/'metrics.csv');s=json.loads((O/'summary.json').read_text());ctrl=pd.read_csv(O/'all_white_control_results.csv');runtime=json.loads((S/'runtime_and_budget.json').read_text());evruntime=json.loads((O/'evaluation_runtime.json').read_text(encoding='utf-8-sig'))
previous=pd.read_csv(R/'results/v107_20261031_comparison/metrics.csv');pd.concat([m[m.seed=='ensemble'],previous[(previous.seed=='ensemble')&(previous.method=='V10.7')]]).to_csv(O/'version_comparison.csv',index=False)
oldfit=[v['exported_global_objective'] for v in fit if v['method']=='v107' and v['seed']=='ensemble'][0];newfit=[v['exported_global_objective'] for v in fit if v['method']=='v108' and v['seed']=='ensemble'][0]
doc=['# V10.8全局证据训练：五种子结果与计算预算','',
'日期2026-10-31。本轮完成全局损失/梯度等价预检、五种子各600步、固定941名单评价、联合约束核验和全白起点控制回放。全部旧结果保留。',
'',
'## 1. 预检与实现','',
'全局损失保持原每面板、每类型组的系数，再对300面板平均，L2只加一次；不是把所有边简单等权。随机非零输出上损失误差为0、输出梯度最大误差约2.0e-16；经过联合约束和共享头的参数梯度，在零起点与8次更新后均通过1e-6容差核验。',
'',
'零增量精确恢复V10.1融合分数及全序。固定全局目标8次预检更新使损失.083397降至.080006，模型有非零学习。53组零均值、333固定节点、2355对次序关系与原可靠度目标保持不变。A/B、旧R及其特征冻结。预检和训练不加载疾病名单，8个新验证背景未加入训练。',
'',
f'最后导出五学生和融合的组均值最大绝对值{checks["max_group_mean_abs"]:.2e}，固定节点增量为0，原保护关系无反转。',
'',
'## 2. 全局模拟目标拟合','',
f'按完全相同目标、系数和L2计算导出的融合分数：V10.7损失{oldfit:.6f}，V10.8损失{newfit:.6f}，下降{100*(oldfit-newfit)/oldfit:.2f}%。逐种子与最后更新前损失保存在global_objective_comparison.csv和per_seed_time_and_comparisons.csv。',
'',
'这支持全池更新能够更充分优化既定模拟目标，但不能据此推导标志物命中提高。辅助数值拟合约.003955没有被用作新榜单或新训练标签。',
'',
'## 3. 识别结果','',
'|方案|Top100|Top500|Top900|Top1000|Top500—1000平均Precision|',
'|---|---:|---:|---:|---:|---:|',
'|V10.1|83|238|393|417|44.87%|',
'|V10.7|75|234|387|418|44.08%|',
'|V10.8|64|235|387|416|43.96%|',
'|HATZFS论文估读|约60|约245|约410|约436|约46.23%|',
'',
'相对V10.7，Top500增加1个命中，Top900不变，Top1000减少2个，区间均值下降约.12个百分点。相对V10.1，Top500/900/1000少3/6/1个，后段均值低约.91个百分点。501截点中0个高于旧榜、2个持平、499个低于旧榜。相对HATZFS论文估读，区间均值低约2.28个百分点，全部截点低于参照；论文参照不是原作者全量原始结果复算。',
'',
'固定主融合为P0+mean(delta)，每种子固定末10记录周期平均增量，未选择最佳种子或检查点。没有达到保住V10.1或超过论文的整段目标，本轮不替换旧候选。',
'',
'## 4. 五种子与全白控制','',
'|种子|Top500|Top900|Top1000|后段平均Precision|全白控制选点数|增量循环与导出秒数|','|---|---:|---:|---:|---:|---:|---:|']
for row in m[m.seed!='ensemble'].itertuples():
    count=int(ctrl[(ctrl.method=='V10.8')&(ctrl.seed==str(row.seed))].actions_to_full_control.iloc[0]);seconds=[b['loop_and_export_seconds'] for b in budgets if b['seed']==int(row.seed)][0]
    doc.append(f'|{row.seed}|{row.hits_500}|{row.hits_900}|{row.hits_1000}|{100*row.tail_precision:.2f}%|{count}|{seconds:.2f}|')
doc.extend(['',
f'五学生后段均值{100*s["single_mean"]:.2f}%，种子标准差{100*s["single_sd"]:.3f}个百分点；留一种子范围{100*s["leave_one_out_min"]:.2f}%—{100*s["leave_one_out_max"]:.2f}%。这是共享同一冻结老师的增量阶段稳定性。',
'',
'全白起点按排名选择尚未受控RNA，执行原N50局部零强迫：V10.1需2294次，V10.7需2289次，V10.8需2285次。V10.8比V10.1少9次（约.39%），比V10.7少4次。五学生中4个少于V10.1，1个多2次。该回放不是PPO重训、全局最小控制集求解或生物实验干预。',
'',
'## 5. 真实耗时与比较次数','',
f'五种子训练进程总运行{runtime["whole_run_seconds"]:.2f}秒，其中冻结模型准备/缓存约{runtime["preparation_seconds"]:.2f}秒，各学生循环与导出时间见表。独立评价、作图和8份静态榜控制回放共{evruntime["evaluation_and_control_seconds"]:.2f}秒。上述为进程实测，不含已存在的HGT/PPO预训练和历史模拟建库，也不含此前预检。',
'',
'每更新10673次成对比较，每种子600步共6403800次，五种子32019000次。V10.7每种子21346次，本轮为300倍。独特比较仍10673条，没有新生物数据，也没有重新生成原模拟题库。此处的比较次数是训练目标中的成对损失求值出现次数，不是新的零强迫模拟动作调用次数；额外预检和评价不混入该训练数。',
'',
'虽然比较访问量增大，已缓存特征下的全局比较被向量化，原实现每步也计算全网分数，所以实际循环耗时未按300倍增长。不能据此声称完整RL训练同样便宜，或把V10.8与V10.7称作同计算/访问预算的架构对照。',
'',
'## 6. 本轮结论','',
'全局训练按设计实现，模拟目标拟合改善，控制选点数出现小幅收益，Top500增加1个命中；但标志物后段总指标未改善。当前证据不支持仅靠更充分拟合既有控制目标即可跨越疾病识别缺口。后续若继续，应先核查更充分拟合造成哪些具体排名变化、以及冻结表征/评分头与疾病证据的关系，不能继续把加大训练量本身当作必然有效的方向。',
'',
f'旧V10.7文件{checks["old_V107_files_unchanged"]}个及核心输入176个哈希核验通过；旧A/B与R参数冻结检查通过。代码：experiments/v108_20261031；预检：results/v108_20261031_preflight；五种子：results/v108_20261031_five_seeds；指标、预算和回放：results/v108_20261031_comparison。',
'',
'## 7. 图注','',
'性能图：pic and tab/Figure_V10_8_相对增量监督与控制效果_20261031.png/.svg。A为后段Precision，B为相对旧榜/论文估读差，C为五学生，D为留一种子。',
'',
'控制图：pic and tab/Figure_V10_8_全白起点控制回放_20261031.png/.svg。A为V10.1、V10.7、V10.8融合榜选点数，B为五学生及融合参照。图由Python/Matplotlib生成，Times New Roman，PNG400dpi及可编辑SVG。'])
text='\n'.join(doc)+'\n';(R/'docs/V10_8全局训练五种子与预算结论_20261031.md').write_text(text,encoding='utf-8');(O/'完整结论与图注.md').write_text(text,encoding='utf-8')
print(pd.DataFrame(fit).to_string(index=False));print(pd.DataFrame(budgets).to_string(index=False));print(json.dumps(checks,ensure_ascii=False,indent=2))
