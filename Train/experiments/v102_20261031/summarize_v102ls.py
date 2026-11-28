"""Record actual V10.2-LS outcomes, including failed original preflight."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v102ls_20261031_comparison'
metrics = pd.read_csv(OUT/'metrics.csv')
metrics = metrics[(metrics.aggregation == 'rank_percentile_mean') & (metrics.scope == 'all')]
tail = pd.read_csv(OUT/'tail_summary.csv')
main = tail[tail.aggregation == 'rank_percentile_mean'].set_index('method')
single = pd.read_csv(OUT/'single_seed_metrics.csv')
leaveout = pd.read_csv(OUT/'leave_one_seed_out.csv')
coverage = pd.read_csv(OUT/'label_free_search_coverage.csv')
checks = json.loads((ROOT/'results/v102ls_20261031_preflight/preflight_checks.json').read_text())
failed = json.loads((ROOT/'results/v102_20261031_preflight_verified/preflight_checks.json').read_text())
preservation = json.loads((ROOT/'results/v102ls_20261031_five_seeds/preservation_checks.json').read_text())
assert checks['passed'] and checks['training_allowed'] and not failed['training_allowed']
assert preservation['passed']
dryrun = pd.read_csv(ROOT/'results/v102ls_20261031_preflight/frozen_background_comparison.csv')
contexts = pd.read_csv(ROOT/'results/v102ls_20261031_preflight/reachable_contexts.csv')

lines = ['# V10.2-LS 背景与合法共享五种子测试', '',
         '日期2026-10-31。原版V10.2仅更改背景，在五种子预检中共同支持不足，没有训练。实际运行的是另存的合法共享修正版V10.2-LS：新背景加每轮轮换后续背景的共同合法采样。',
         '修正没有改模型、损失及其权重、评分汇总、网络、训练周期或数据；改变了共享候选的采样资格，因此不能写成“与V10.1仅背景不同”。', '',
         '## 1. 实际背景与重放', '|种子|20%|40%|60%|80%|', '|---|---:|---:|---:|---:|']
for seed in range(2026, 2031):
    rows = contexts[(contexts.seed == seed) & (contexts.target > 0)].sort_values('target')
    assert rows.replay_exact.all()
    lines.append('|'+str(seed)+'|'+'|'.join(f'{value:.2%}' for value in rows.actual)+'|')
lines += ['', '所有背景均从全白状态重放一致，候选能补足22个，A/B冻结和有限特征检查通过。', '',
          '## 2. 无标签共同支持检查',
          '|种子|不同候选数|平均共同合法背景|仅初始回退|续程相关贡献比例|', '|---|---:|---:|---:|---:|']
for row in dryrun[dryrun.method == 'V10.2_coverage_backgrounds'].itertuples():
    lines.append(f'|{row.seed}|{row.unique_candidates_all_cycles}|{row.mean_common_contexts_positive_pairs:.2f}|'
                 f'{row.initial_only_fraction_positive_pairs:.2%}|{row.continuation_dependent_fraction:.2%}|')
lines += ['', '表内为修正版的同条件30轮干跑（原始CSV沿用帮助函数的通用方法名，目录与protocol明确为V10.2-LS）。不更新参数，不读取已知名单。',
          f'旧背景续程相关贡献比例{checks["old_continuation_dependent_fraction"]:.2%}，修正版新背景{checks["new_continuation_dependent_fraction"]:.2%}。原版事前门槛未放宽。',
          '每对共享候选至少有初始和轮换后续两个共同背景，这是采样规则保证的合法性，不意味着这些背景相互独立或偏好必然一致。', '',
          '## 3. 实际训练覆盖', '|方案|每种子平均不同候选数|候选×背景次数|模拟动作调用|', '|---|---:|---:|---:|']
for name in ['V7', 'V9', 'V10.1', 'V10.2-LS']:
    d = coverage[coverage.method == name].mean(numeric_only=True)
    lines.append(f'|{name}|{d.unique_candidates_all_cycles:.1f}|{d.root_context_evaluations:.0f}|{d.simulation_calls:.1f}|')
lines += ['', '## 4. 五模型固定主汇总', '|方案|Top500命中|Top900命中|Top1000命中|后段平均Precision|', '|---|---:|---:|---:|---:|']
for name in ['AB', 'V7', 'V9', 'V10', 'V10.1', 'V10.2-LS']:
    d = metrics[metrics.method == name].set_index('top_k')
    lines.append(f'|{name}|{int(d.loc[500,"hits"])}|{int(d.loc[900,"hits"])}|{int(d.loc[1000,"hits"])}|'
                 f'{main.loc[name,"precision_mean_500_1000"]:.2%}|')
new = main.loc['V10.2-LS']
lines += ['', f'HATZFS论文曲线估读区间均值约{new.paper_precision_mean_estimate:.2%}；本版差{new.mean_difference_pp:+.2f}个百分点，'
          f'501个截点中高于参照{int(new.cutoffs_above_paper)}个，最差差值{new.minimum_difference_pp:+.2f}个百分点。',
          '估读参照不是同网络同预算的源代码复跑结果；累计截点不当作独立重复。']
for name in ['V10.1', 'V7', 'V9']:
    delta = 100*(new.precision_mean_500_1000-main.loc[name, 'precision_mean_500_1000'])
    old_hits = int(metrics[(metrics.method == name) & (metrics.top_k == 1000)].hits.iloc[0])
    new_hits = int(metrics[(metrics.method == 'V10.2-LS') & (metrics.top_k == 1000)].hits.iloc[0])
    lines.append(f'相对{name}：后段均值变化{delta:+.2f}个百分点，Top1000命中变化{new_hits-old_hits:+d}。')
lines += ['', '## 5. 单种子与稳定性', '|种子|Top500|Top900|Top1000|后段平均Precision|', '|---|---:|---:|---:|---:|']
for row in single[single.method == 'V10.2-LS'].itertuples():
    lines.append(f'|{row.seed}|{row.hits_500}|{row.hits_900}|{row.hits_1000}|{row.precision_mean_500_1000:.2%}|')
lines += ['', '|方案|单模型均值 ± 种子标准差|去一种子后的四模型范围|', '|---|---:|---:|']
for name in ['V7', 'V9', 'V10.1', 'V10.2-LS']:
    s = single[single.method == name].precision_mean_500_1000
    l = leaveout[leaveout.method == name].precision_mean_500_1000
    lines.append(f'|{name}|{s.mean():.2%} ± {s.std(ddof=1)*100:.2f}个百分点|{l.min():.2%}—{l.max():.2%}|')
lines += ['', '单模型五种子平均与五模型融合成绩分开报告。去种子结果互相重叠，不当独立验证集。原始评分平均作为预定辅助汇总同时保存，不根据哪种更好更换主口径。', '',
          '## 6. 训练及结果保护',
          '每种子30周期、600次R优化；A/B及原HGT/PPO冻结，没有新增表达数据、评价名单监督、按TopK调权或自动追加训练。',
          f'核心输入{preservation["old_files_unchanged"]}个文件哈希检查通过。旧框架、模型、CSV和图均保留。',
          '原版失败预检：results/v102_20261031_preflight_verified；修正版预检、训练及比较位于results/v102ls_20261031_*。',
          '代码及修正版说明：experiments/v102_20261031；图：pic and tab/Figure_V10_2_LS_全阶段背景与合法共享_20261031.png/.pdf/.svg。']
text = '\n'.join(lines)+'\n'
(OUT/'实验结论与背景检查.md').write_text(text, encoding='utf-8')
target = ROOT/'docs/V10_2_LS实验结论与背景检查_20261031.md'
assert not target.exists()
target.write_text(text, encoding='utf-8')
print(text)
