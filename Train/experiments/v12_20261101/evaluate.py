from pathlib import Path
import torch
import numpy as np
import pandas as pd
import sys,json,time,hashlib
R=Path(__file__).resolve().parents[2];S=R/'results/v12_20261101_five_seeds';O=R/'results/v12_20261101_comparison';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'src'))
from rna_controlrank.data import Data
from rna_controlrank.environment import Simulator
start=time.perf_counter();data=Data('cpu');parts=[np.load(S/f'seed{s}/final_components.npz') for s in range(2026,2031)]
base=parts[0]['base'];fused=base+np.mean([v['correction'] for v in parts],axis=0)
sim=Simulator(data);rows=[]
for name,seed,score in [('V10.1','ensemble',base),('V12','ensemble',fused)]+[('V12',str(s),v['score']) for s,v in zip(range(2026,2031),parts)]:
    black=np.zeros(data.nodes,bool);count=0
    for node in np.lexsort((np.arange(data.nodes),-score)):
        if black[node]:continue
        black,_,done=sim.transition(black,int(node));count+=1
        if done:break
    assert black.all();rows.append({'method':name,'seed':seed,'actions_to_full_control':count})
assert rows[0]['actions_to_full_control']==2294
pd.DataFrame(rows).to_csv(O/'all_white_control_results.csv',index=False)
protocol=json.loads((S/'protocol.json').read_text());budget=[]
for seed in range(2026,2031):
    summary=json.loads((S/f'seed{seed}/summary.json').read_text());log=pd.read_csv(S/f'seed{seed}/training_log.csv');assert len(log)==600
    assert log.prior_KL.max()<=protocol['epsilon']+1e-10
    budget.append({'seed':seed,**summary,'max_training_prior_KL':float(log.prior_KL.max())})
pd.DataFrame(budget).to_csv(O/'training_budget.csv',index=False)
sources=json.loads((S/'frozen_sources.json').read_text());assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in sources.items())
pd.testing.assert_frame_equal(pd.read_csv(S/'full_pool.csv'),pd.read_csv(R/'results/v12_20261101_preflight/full_pool.csv'))
checks={'passed':True,'frozen_sources_preserved':len(sources),'preflight_train_evidence_identical':True,'prior_budget':protocol['epsilon'],
 'ranking_pair_occurrences_five_seeds':sum(b['pair_occurrences'] for b in budget),'prior_pair_occurrences_five_seeds':sum(b['prior_pair_occurrences'] for b in budget),
 'control_and_audit_seconds':time.perf_counter()-start}
write=lambda p,v:p.write_text(json.dumps(v,indent=2),encoding='utf-8');write(O/'final_checks.json',checks)
metrics=pd.read_csv(O/'metrics.csv');summary=json.loads((O/'summary.json').read_text());coverage=json.loads((S/'crossfit_coverage.json').read_text());runtime=json.loads((S/'runtime.json').read_text())
def md(df):return '|'+ '|'.join(df.columns)+'|\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('|'+ '|'.join(map(str,r))+'|' for r in df.itertuples(index=False,name=None))
doc=['# V12结构条件化控制优势：五种子实验结论','',
'日期2026-11-01。冻结A/B和旧R，不引入额外数据，不使用疾病名单调权。全部历史结果保留。',
'','## 本轮实施与预检','',
'每个RNA整体分配到5折之一，其全部状态和续程记录均不参与预测自身的基线拟合。基线为固定alpha=1的Ridge，输入标准化后的度数、分类型白色邻居数、受控比例、类型及平方/交互项；标准化和残差尺度仅来自训练折。',
'','预检发现99000条模拟观测中42条边际贡献为负、最低−9，因此将原设想的log1p改为带符号asinh；不截断或删除负贡献，失败预检已保留。基线预测的是该变换后的贡献，不是额外疾病信息。',
'',md(pd.DataFrame(coverage['folds'])),
'',f"跨背景非零比较{coverage['nonzero_pairs']}条，涉及{coverage['nodes_with_nonzero_evidence']}个RNA；三类型覆盖{coverage['type_coverage']}，每对至少{coverage['minimum_common_contexts']}个共同合法背景。为保持比较范围和原联合约束，本轮仍使用原10673条比较及其权重，未扩大原证据图。",
'','全网保序采用固定随机置换上的4组循环配对，每个节点均参与，总计12656对。原计划按旧单模型分歧得到预算0.1411，接近无区分偏好KL0.1543，过宽，因此停止了未评价尝试并保留记录。最终使用旧五模型共识去掉一个模型后的成对KL分歧中位数作为预算；超过预算时沿零增量方向缩回边界。这是成对偏好信任域，不是所有节点绝不换位。原组零均值、固定节点和稀疏次序约束继续保留。',
'',f"KL预算{protocol['epsilon']:.8f}；无区分偏好对应KL={protocol['uninformative_KL']:.8f}。预算在查看本轮生物指标前固定。投影的活跃边界梯度数值核验和非零学习预检通过。",
'','新目标是KL(sigmoid(旧分差+可靠条件优势) || sigmoid(新分差))，不再要求绝对概率逼近模拟胜率，不额外按TopK加权。使用原47维冻结特征和47→64→1头；不加入V11重建模块。',
'','## 排名结果','',md(metrics),
'',f"V12融合后段平均Precision={100*summary['tail_mean']:.3f}%，V10.1={100*summary['old_tail_mean']:.3f}%，论文曲线估读={100*summary['paper_estimated_tail_mean']:.3f}%。相对V10.1的高/平/低截点数{summary['vs_old_above_equal_below']}；相对论文估读{summary['vs_paper_above_equal_below']}。",
'',f"五种子后段标准差{100*summary['single_sd']:.3f}个百分点；留一融合范围{100*summary['leave_one_out_min']:.3f}%—{100*summary['leave_one_out_max']:.3f}%。共享旧老师，仅衡量增量阶段稳定性。",
'','## 全白控制','',md(pd.DataFrame(rows)),
'','## 预算与保存','',f"训练进程{runtime['seconds']:.2f}秒（含基线交叉拟合、冻结特征准备和五种子600步；不含旧预训练和预检）。证据损失比较出现{checks['ranking_pair_occurrences_five_seeds']}次；日志中的保序配对检查出现{checks['prior_pair_occurrences_five_seeds']}次。信任域越界时的二分内部检查另有开销，未将其计作新增模拟。新零强迫模拟题库调用0，复用原题库；全白控制回放另外执行。",
'','预检与训练的目标表完全一致。原核心文件指纹与旧模型冻结检查通过。详细文件：results/v12_20261101_preflight、results/v12_20261101_five_seeds、results/v12_20261101_comparison。',
'','图由Python/Matplotlib生成，Times New Roman，PNG400dpi和SVG；HATZFS参照为论文曲线估读，非作者原始分数复算。']
(R/'docs/V12结构条件化控制优势五种子结论_20261101.md').write_text('\n'.join(doc),encoding='utf-8')
print(metrics.to_string(index=False));print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(checks));print(json.dumps(runtime))
