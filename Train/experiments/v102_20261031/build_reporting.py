"""Derive separate V10.2-LS reports; preserve all earlier output paths."""
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent


def replace(text, old, new, expected=1):
    assert text.count(old) == expected, (old, text.count(old))
    return text.replace(old, new)


source = ROOT/'experiments/v101_20261031/report_v101.py'
text = source.read_text(encoding='utf-8')
text = replace(text, "'results/v101_20261031_comparison'", "'results/v102ls_20261031_comparison'")
text = replace(text, "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1']",
               "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS']")
text = replace(text, "        elif name == 'V10.1':",
               "        elif name == 'V10.2-LS':\n            path = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}/rna_ranking.csv'\n        elif name == 'V10.1':")
text = replace(text, "folder = ROOT / f'results/v101_20261031_five_seeds/seed{seed}'",
               "folder = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}'")
text = replace(text, "for baseline in ['AB', 'V7', 'V8', 'V9', 'V10']:",
               "for baseline in ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1']:")
text = replace(text, "paired[f'V10.1_minus_{baseline}_pp'] = 100*(paired['V10.1']-paired[baseline])",
               "paired[f'V10.2-LS_minus_{baseline}_pp'] = 100*(paired['V10.2-LS']-paired[baseline])")
text = replace(text, "'V10.1': '#C95454'", "'V10.1': '#D58B88', 'V10.2-LS': '#C95454'")
text = replace(text, "name == 'V10.1' else 1.5", "name == 'V10.2-LS' else 1.5")
text = replace(text, 'fig.legend(handles, labels, ncol=4', 'fig.legend(handles, labels, ncol=5')
text = replace(text, 'Figure_V10_1_部分共享候选与稳定性_20261031',
               'Figure_V10_2_LS_全阶段背景与合法共享_20261031')
text = replace(text, '# V10.1 五种子冻结测试结果', '# V10.2-LS 五种子冻结测试结果')
text = replace(text, '## 五个V10.1种子', '## 五个V10.2-LS种子')
text = replace(text, "singles.method == 'V10.1'", "singles.method == 'V10.2-LS'", expected=2)
text = replace(text, 'V10.1训练预算和最终公式', 'V10.2-LS训练预算和最终公式')
text = replace(text, '本次冻结A/B及其HGT/PPO，保留V10模型与损失，仅将候选改为12个共享加按背景补足22个。五个种子全部完成后统一评价；没有新增数据或指标特定调权。',
               '本次冻结A/B及其HGT/PPO，保留V10.1模型与损失，采用20/40/60/80%可达背景，并按轮换后续背景的共同合法池采样共享12候选，各背景补足22个。原版V10.2共同支持预检失败未训练，当前结果明确为合法共享修正版V10.2-LS。没有新增数据或指标特定调权。')
target = FOLDER/'report_v102ls.py'
assert not target.exists(), target
target.write_text(text, encoding='utf-8')

diagnostic = ROOT/'experiments/v101_20261031/diagnose_v101.py'
text = diagnostic.read_text(encoding='utf-8')
text = replace(text, "'results/v101_20261031_comparison'", "'results/v102ls_20261031_comparison'")
text = replace(text, "for name in ['V7', 'V9', 'V10', 'V10.1']:",
               "for name in ['V7', 'V9', 'V10', 'V10.1', 'V10.2-LS']:")
text = replace(text, "        elif name == 'V10.1':",
               "        elif name == 'V10.2-LS':\n            folder = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}'\n        elif name == 'V10.1':")
text = replace(text, "if name in ['V10', 'V10.1']:", "if name in ['V10', 'V10.1', 'V10.2-LS']:")
text = replace(text, "pd.read_csv(folder/'rna_ranking.csv')",
               "pd.read_csv(folder/'rna_ranking.csv', usecols=['compact_id', 'ranking_score'])")
diagnostic_target = FOLDER/'diagnose_v102ls.py'
assert not diagnostic_target.exists(), diagnostic_target
diagnostic_target.write_text(text, encoding='utf-8')
(FOLDER/'reporting_provenance.json').write_text(json.dumps({
    'report_template_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'diagnostic_template_sha256': hashlib.sha256(diagnostic.read_bytes()).hexdigest(),
    'outputs': [str(target), str(diagnostic_target)], 'old_templates_unchanged': True}, indent=2), encoding='utf-8')
print('Prepared independent V10.2-LS reporting and diagnostics.')
