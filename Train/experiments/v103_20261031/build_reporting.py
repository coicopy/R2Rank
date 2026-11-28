"""Independent V10.3 reporting, using verified earlier metric/plot templates."""
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent


def replace(text, old, new, expected=1):
    assert text.count(old) == expected, (old, text.count(old))
    return text.replace(old, new)


source = ROOT/'experiments/v102_20261031/report_v102ls.py'
text = source.read_text(encoding='utf-8')
text = replace(text, "'results/v102ls_20261031_comparison'", "'results/v103_20261031_comparison'")
text = replace(text, "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS']",
               "NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS', 'V10.3']")
text = replace(text, "        elif name == 'V10.2-LS':",
               "        elif name == 'V10.3':\n            path = ROOT / f'results/v103_20261031_five_seeds/seed{seed}/rna_ranking.csv'\n        elif name == 'V10.2-LS':")
text = replace(text, "folder = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}'",
               "folder = ROOT / f'results/v103_20261031_five_seeds/seed{seed}'")
text = replace(text, "for baseline in ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1']:",
               "for baseline in ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS']:")
text = replace(text, "paired[f'V10.2-LS_minus_{baseline}_pp'] = 100*(paired['V10.2-LS']-paired[baseline])",
               "paired[f'V10.3_minus_{baseline}_pp'] = 100*(paired['V10.3']-paired[baseline])")
text = replace(text, "training, query_rows = [], []", "training, query_rows = [], []\nshared_questions = {r['cycle']: r for r in [json.loads(line) for line in (ROOT/'results/v103_20261031_five_seeds/shared_bank/questions.jsonl').read_text(encoding='utf-8').splitlines()]}")
text = replace(text, "target = record['global_supervision']", "target = shared_questions[record['cycle']]['global_supervision']")
text = replace(text, "target['all_contexts_pair_fraction']", "float((support == 5).mean())")
text = replace(text, "'V10.2-LS': '#C95454'", "'V10.2-LS': '#B78E6B', 'V10.3': '#C95454'")
text = replace(text, "name == 'V10.2-LS' else 1.5", "name == 'V10.3' else 1.5")
text = replace(text, 'Figure_V10_2_LS_全阶段背景与合法共享_20261031', 'Figure_V10_3_共识增量排序与稳定性_20261031')
text = replace(text, '# V10.2-LS 五种子冻结测试结果', '# V10.3 五种子冻结测试结果')
text = replace(text, '## 五个V10.2-LS种子', '## 五个V10.3种子')
text = replace(text, "singles.method == 'V10.2-LS'", "singles.method == 'V10.3'", expected=2)
text = replace(text, 'V10.2-LS训练预算和最终公式在实验方案.md中预先固定。', 'V10.3训练预算和最终公式在实施参数.md中预先固定；共同题库只建一次，五个学生复用相同问题。')
text = replace(text, '本次冻结A/B及其HGT/PPO，保留V10.1模型与损失，采用20/40/60/80%可达背景，并按轮换后续背景的共同合法池采样共享12候选，各背景补足22个。原版V10.2共同支持预检失败未训练，当前结果明确为合法共享修正版V10.2-LS。没有新增数据或指标特定调权。',
               'V10.3冻结A/B与旧V10.1 R，以原全量导出分数加零初始化增量头生成新评分。预检精确恢复原榜后，五个学生使用相同模拟题训练；模拟状态与出榜状态单独缓存。没有新增数据或指标特定调权。')
target = FOLDER/'report_v103.py'; assert not target.exists()
target.write_text(text, encoding='utf-8')

diagnostic = ROOT/'experiments/v103_20261031/analyze_ensemble.py'
text = diagnostic.read_text(encoding='utf-8')
text = replace(text, "OUT = ROOT/'results/v103_20261031_ensemble_diagnosis'", "OUT = ROOT/'results/v103_20261031_comparison/ensemble_diagnosis'")
text = replace(text, 'OUT.mkdir(exist_ok=True)', 'OUT.mkdir(parents=True, exist_ok=False)')
text = replace(text, "METHODS = {'V10.1': 'v101', 'V10.2-LS': 'v102ls'}", "METHODS = {'V10.1': 'v101', 'V10.2-LS': 'v102ls', 'V10.3': 'v103'}")
text = replace(text, "'results/v102ls_20261031_comparison/tail_summary.csv'", "'results/v103_20261031_comparison/tail_summary.csv'")
text = replace(text, "after = aggregate_rank['V10.2-LS'] <= cutoff", "after = aggregate_rank['V10.3'] <= cutoff")
diagnostic_target = FOLDER/'diagnose_v103.py'; assert not diagnostic_target.exists()
diagnostic_target.write_text(text, encoding='utf-8')
(FOLDER/'reporting_provenance.json').write_text(json.dumps({
    'report_template_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'diagnostic_template_sha256': hashlib.sha256(diagnostic.read_bytes()).hexdigest(),
    'old_templates_unchanged': True, 'outputs': [str(target), str(diagnostic_target)]}, indent=2), encoding='utf-8')
print('V10.3 reporting prepared; all output paths are independent.')
