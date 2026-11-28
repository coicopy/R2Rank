"""Record V10.1 outcomes after all five seeds finish; never chooses new settings."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v101_20261031_comparison'
metrics = pd.read_csv(OUT/'metrics.csv')
tail = pd.read_csv(OUT/'tail_summary.csv')
main = tail[tail.aggregation == 'rank_percentile_mean'].set_index('method')
metrics = metrics[(metrics.aggregation == 'rank_percentile_mean') & (metrics.scope == 'all')]
single = pd.read_csv(OUT/'single_seed_metrics.csv')
leaveout = pd.read_csv(OUT/'leave_one_seed_out.csv')
coverage = pd.read_csv(OUT/'label_free_search_coverage.csv')
dryrun = pd.read_csv(ROOT/'results/v101_20261031_preflight/frozen_coverage_check.csv')
checks = json.loads((ROOT/'results/v101_20261031_preflight/preflight_checks.json').read_text())
preservation = json.loads((ROOT/'results/v101_20261031_five_seeds/preservation_checks.json').read_text())
assert checks['passed'] and checks['coverage_recovered_for_all_five_seeds'] and preservation['passed']

lines = ['# V10.1 实验结论与复查说明', '',
         '日期2026-10-31。本轮仅修改候选组织：12个共享（三类各4个），各背景按合法性补足22个。模型结构、损失及其系数、评分汇总沿用V10。',
         '先完成五种子无标签覆盖检查，再完成五种子各30周期R训练，最后统一评价。A/B及其HGT/PPO冻结，无新增数据或按TopK调权。', '',
         '## 实现检查与覆盖',
         f'最终导出总分收到非零梯度（范数{checks["final_export_score_gradient_norm"]:.6f}）；仅该损失更新四步使固定例子损失从{checks["global_only_loss_before"]:.6f}降至{checks["global_only_loss_after"]:.6f}。',
         '缺失候选跳过、局部补足、类型耗尽时再分配、背景可达、共享续程及A/B冻结均通过检查。',
         '|种子|干跑V10不同候选|干跑V10.1不同候选|V10.1候选×背景次数|', '|---|---:|---:|---:|']
for seed in range(2026, 2031):
    d = dryrun[dryrun.seed == seed].set_index('method')
    lines.append(f'|{seed}|{int(d.loc["V10_all_shared", "unique_candidates_all_cycles"])}|'
                 f'{int(d.loc["V10.1_partial_shared", "unique_candidates_all_cycles"])}|'
                 f'{int(d.loc["V10.1_partial_shared", "root_context_evaluations"])}|')
lines += ['', '干跑为同一个初始冻结R的30轮配对检查，不含参数更新；下表为实际训练时的适应性采样覆盖，两者不混用。',
          '|方案|训练中平均不同候选数|每周期平均不同候选数|候选×背景次数|模拟动作调用|', '|---|---:|---:|---:|---:|']
for name in ['V7', 'V9', 'V10', 'V10.1']:
    d = coverage[coverage.method == name].mean(numeric_only=True)
    lines.append(f'|{name}|{d.unique_candidates_all_cycles:.1f}|{d.mean_unique_candidates_per_cycle:.2f}|'
                 f'{d.root_context_evaluations:.0f}|{d.simulation_calls:.1f}|')
lines += ['', 'V10.1补足了V10跳过的候选位置，实际模拟量恢复；总优化更新次数相同不代表实际模拟调用量相同。', '',
          '## 五模型固定主汇总', '|方案|Top500命中|Top900命中|Top1000命中|后段平均Precision|', '|---|---:|---:|---:|---:|']
for name in ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1']:
    d = metrics[metrics.method == name].set_index('top_k')
    lines.append(f'|{name}|{int(d.loc[500,"hits"])}|{int(d.loc[900,"hits"])}|{int(d.loc[1000,"hits"])}|'
                 f'{main.loc[name,"precision_mean_500_1000"]:.2%}|')
new = main.loc['V10.1']
lines += ['', f'HATZFS论文曲线估读的区间均值约{new.paper_precision_mean_estimate:.2%}。V10.1相差{new.mean_difference_pp:+.2f}个百分点，'
          f'501个截点中高于参照{int(new.cutoffs_above_paper)}个，最差差值{new.minimum_difference_pp:+.2f}个百分点。',
          '论文参照为估读曲线，不是当前网络上同预算复跑结果。']
for name in ['V10', 'V7', 'V9']:
    delta = 100*(new.precision_mean_500_1000-main.loc[name, 'precision_mean_500_1000'])
    old_hits = int(metrics[(metrics.method == name) & (metrics.top_k == 1000)].hits.iloc[0])
    new_hits = int(metrics[(metrics.method == 'V10.1') & (metrics.top_k == 1000)].hits.iloc[0])
    lines.append(f'相对{name}，V10.1后段均值变化{delta:+.2f}个百分点，Top1000命中变化{new_hits-old_hits:+d}。')
lines += ['', '## 五种子表现与稳定性', '|种子|Top500|Top900|Top1000|后段平均Precision|', '|---|---:|---:|---:|---:|']
for row in single[single.method == 'V10.1'].itertuples():
    lines.append(f'|{row.seed}|{row.hits_500}|{row.hits_900}|{row.hits_1000}|{row.precision_mean_500_1000:.2%}|')
lines += ['', '|方案|单模型后段均值 ± 种子标准差|去一个种子四模型范围|', '|---|---:|---:|']
for name in ['V7', 'V9', 'V10', 'V10.1']:
    s = single[single.method == name].precision_mean_500_1000
    l = leaveout[leaveout.method == name].precision_mean_500_1000
    lines.append(f'|{name}|{s.mean():.2%} ± {s.std(ddof=1)*100:.2f}个百分点|{l.min():.2%}—{l.max():.2%}|')
lines += ['', '五模型融合成绩与单模型五种子均值是不同指标。去种子圆点相互重叠，累计TopK也相互相关，不作独立重复t检验。',
          '原始分数平均为预定辅助汇总，全部保存在tail_summary.csv与metrics.csv；没有根据哪种汇总更好来替换主口径。', '',
          '## 结果解释的边界',
          '本轮能够确认候选覆盖的变化及其伴随的预测表现，不能从一次完整框架比较中隔离推断某一模块的因果贡献。控制模拟贡献与疾病关联标志物命中仍是不同目标。',
          '没有自动追加新参数、挑选最好种子或启动其他框架训练。是否继续沿此方向，应结合整段曲线、单种子和融合敏感性一起判断。', '',
          '## 保存与复现',
          f'原核心输入{preservation["old_files_unchanged"]}个文件的哈希检查通过。代码、日志、模型、指标、候选诊断和图均另存新路径。',
          '- D:/R2Rank/experiments/v101_20261031/',
          '- D:/R2Rank/results/v101_20261031_preflight/',
          '- D:/R2Rank/results/v101_20261031_five_seeds/',
          '- D:/R2Rank/results/v101_20261031_comparison/',
          '- D:/R2Rank/pic and tab/Figure_V10_1_部分共享候选与稳定性_20261031.png/.pdf/.svg']
text = '\n'.join(lines)+'\n'
(OUT/'实验结论与覆盖检查.md').write_text(text, encoding='utf-8')
target = ROOT/'docs/V10_1实验结论与覆盖检查_20261031.md'
assert not target.exists()
target.write_text(text, encoding='utf-8')
print(text)
