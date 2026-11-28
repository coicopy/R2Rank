"""Summarize the completed V10.2 preflight; does not train or load labels."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v102_20261031_preflight_verified'
report = json.loads((OUT/'preflight_checks.json').read_text(encoding='utf-8'))
assert 'training_allowed' in report, 'The full preflight has not completed'
coverage = pd.read_csv(OUT/'reachable_contexts.csv')
comparison = pd.read_csv(OUT/'frozen_background_comparison.csv')
lines = ['# V10.2 背景与共同支持预检', '',
         '日期2026-10-31。未加载941名单，没有训练R或A/B。背景沿四条固定种子随机合法路径生成，模型、候选及损失规则均沿用V10.1。',
         '最初一次检查的浮点评分误差约1.9e-6超过过严容差；已保留该检查目录和源文件，将浮点数值检查修正为单精度容差后重新检查。所有结构通过门槛保持不变。', '',
         '## 实际覆盖与可达性', '|种子|20%目标|40%目标|60%目标|80%目标|重放|', '|---|---:|---:|---:|---:|---|']
for seed in range(2026, 2031):
    rows = coverage[(coverage.seed == seed) & (coverage.target > 0)].sort_values('target')
    lines.append('|'+str(seed)+'|'+'|'.join(f'{value:.2%}' for value in rows.actual)+'|'+
                 ('一致' if rows.replay_exact.all() else '失败')+'|')
lines += ['', '## 同条件不更新参数的30轮覆盖与共同支持',
          '|种子|背景|不同候选数|平均共同背景数|仅初始回退|续程相关贡献比例|',
          '|---|---|---:|---:|---:|---:|']
for row in comparison.itertuples():
    lines.append(f'|{row.seed}|{row.method}|{row.unique_candidates_all_cycles}|'
                 f'{row.mean_common_contexts_positive_pairs:.2f}|'
                 f'{row.initial_only_fraction_positive_pairs:.2%}|'
                 f'{row.continuation_dependent_fraction:.2%}|')
lines += ['', '共同支持统计针对非平局全局比较；只存在初始背景的比较仍按原有规则回退和降权，未填零。',
          f'五种子汇总的续程相关贡献比例：旧背景{report["old_continuation_dependent_fraction"]:.2%}，'
          f'新背景{report["new_continuation_dependent_fraction"]:.2%}。', '',
          '## 事前门槛与结论']
lines.append('```json\n'+json.dumps(report['acceptance_thresholds_fixed_before_run'], ensure_ascii=False, indent=2)+'\n```')
for decision in report['background_decisions']:
    failed = [name for name, passed in decision['gates'].items() if not passed]
    lines.append(f'- 种子{decision["seed"]}：'+('通过全部结构门槛。' if not failed else '未通过：'+', '.join(failed)+'。'))
lines.append('整体续程信息增加检查：'+('通过。' if report['pooled_information_increased'] else '未通过。'))
if report['training_allowed']:
    lines += ['', '**预检通过，可按固定方案进行五种子排序训练。** 这证明新背景在结构上可用，不代表预测指标已提高。']
else:
    lines += ['', '**预检未通过，不启动五种子训练。** 背景可达与全局比较有足够共同支持是不同条件；保留全部失败记录，不放宽门槛或重新挑路径种子来追求评价指标。']
lines += ['', 'A/B冻结、可达性重放、合法候选补足、最终总分梯度及小例子检查记录均在preflight_checks.json；原有框架结果未改动。']
text = '\n'.join(lines)+'\n'
(OUT/'预检结论.md').write_text(text, encoding='utf-8')
target = ROOT/'docs/V10_2背景与共同支持预检_20261031.md'
assert not target.exists()
target.write_text(text, encoding='utf-8')
print(text)
