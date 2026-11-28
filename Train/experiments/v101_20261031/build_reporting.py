"""Reuse verified V10 plotting/evaluation without changing earlier artifacts.

Writes derived scripts only inside this new experiment folder. Replacements
are guarded so a changed upstream template fails instead of running old paths.
"""
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent


def replace(text, old, new, expected=1):
    assert text.count(old) == expected, (old, text.count(old))
    return text.replace(old, new)


source = ROOT/'experiments/v10_20261031/report_v10.py'
text = source.read_text(encoding='utf-8')
text = replace(text, "'results/v10_20261031_comparison'", "'results/v101_20261031_comparison'")
text = replace(text, "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10']", "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1']")
text = replace(text, "        elif name in ['V9', 'V10']:",
               "        elif name == 'V10.1':\n            path = ROOT / f'results/v101_20261031_five_seeds/seed{seed}/rna_ranking.csv'\n        elif name in ['V9', 'V10']:")
text = replace(text, "folder = ROOT / f'results/v10_20261031_five_seeds/seed{seed}'",
               "folder = ROOT / f'results/v101_20261031_five_seeds/seed{seed}'")
text = replace(text, "for baseline in ['AB', 'V7', 'V8', 'V9']:", "for baseline in ['AB', 'V7', 'V8', 'V9', 'V10']:")
text = replace(text, "paired[f'V10_minus_{baseline}_pp'] = 100*(paired.V10-paired[baseline])",
               "paired[f'V10.1_minus_{baseline}_pp'] = 100*(paired['V10.1']-paired[baseline])")
text = replace(text, "'V10': '#C95454'", "'V10': '#95A7B8', 'V10.1': '#C95454'")
text = replace(text, "name == 'V10' else 1.5", "name == 'V10.1' else 1.5")
text = replace(text, "Figure_V10_多背景全局排序与稳定性_20261031", "Figure_V10_1_部分共享候选与稳定性_20261031")
text = replace(text, "# V10 五种子冻结测试结果", "# V10.1 五种子冻结测试结果")
text = replace(text, "## 五个V10种子", "## 五个V10.1种子")
text = replace(text, "singles.method == 'V10'", "singles.method == 'V10.1'", expected=2)
text = replace(text, 'V10训练预算和最终公式', 'V10.1训练预算和最终公式')
text = replace(text, '"""Fixed-protocol V10 evaluation, stability tables and publication-style plot."""',
               '"""Fixed-protocol V10.1 evaluation, derived from verified V10 reporting."""')
text = replace(text, '本次冻结A/B及其HGT/PPO，在V7结构基础上训练R。五个种子全部完成后统一评价；没有新增数据或指标特定调权。',
               '本次冻结A/B及其HGT/PPO，保留V10模型与损失，仅将候选改为12个共享加按背景补足22个。五个种子全部完成后统一评价；没有新增数据或指标特定调权。')
assert 'OUT = ROOT / \'results/v101_' in text
assert "folder = ROOT / f'results/v101_" in text
target = FOLDER/'report_v101.py'
assert not target.exists(), target
target.write_text(text, encoding='utf-8')

diagnostic_source = ROOT/'experiments/v10_20261031/diagnose_v10.py'
text = diagnostic_source.read_text(encoding='utf-8')
text = replace(text, "'results/v10_20261031_comparison'", "'results/v101_20261031_comparison'")
text = replace(text, "for name in ['V7', 'V9', 'V10']:", "for name in ['V7', 'V9', 'V10', 'V10.1']:")
text = replace(text, "        else:\n            folder = ROOT / f'results/{name.lower()}_20261031_five_seeds/seed{seed}'",
               "        elif name == 'V10.1':\n            folder = ROOT / f'results/v101_20261031_five_seeds/seed{seed}'\n        else:\n            folder = ROOT / f'results/{name.lower()}_20261031_five_seeds/seed{seed}'")
text = replace(text, "if name == 'V10':", "if name in ['V10', 'V10.1']:")
diagnostic_target = FOLDER/'diagnose_v101.py'
assert not diagnostic_target.exists(), diagnostic_target
diagnostic_target.write_text(text, encoding='utf-8')

manifest = {'report_template_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'diagnostic_template_sha256': hashlib.sha256(diagnostic_source.read_bytes()).hexdigest(),
            'generated_files': [str(target), str(diagnostic_target)],
            'old_templates_not_modified': True}
(FOLDER/'reporting_provenance.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(json.dumps(manifest))
