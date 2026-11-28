"""Record the full V10.3 outcome, identity check, common-bank audit and stability."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/v103_20261031_comparison'
RUN = ROOT/'results/v103_20261031_five_seeds'
checks = json.loads((ROOT/'results/v103_20261031_preflight/preflight_checks.json').read_text())
bank = json.loads((RUN/'shared_bank/manifest.json').read_text())
preservation = json.loads((RUN/'preservation_checks.json').read_text())
assert checks['passed'] and preservation['passed']
assert checks['shared_bank_sha256'] == bank['bank_sha256']
metrics = pd.read_csv(OUT/'metrics.csv')
metrics = metrics[(metrics.aggregation == 'rank_percentile_mean') & (metrics.scope == 'all')]
tail = pd.read_csv(OUT/'tail_summary.csv')
tail = tail[tail.aggregation == 'rank_percentile_mean'].set_index('method')
single = pd.read_csv(OUT/'single_seed_metrics.csv')
loo = pd.read_csv(OUT/'leave_one_seed_out.csv')
diagnostic = pd.read_csv(OUT/'ensemble_diagnosis/summary.csv').set_index('method')
pairs = pd.read_csv(OUT/'ensemble_diagnosis/seed_pair_agreement.csv')
audit = []
for seed in range(2026, 2031):
    folder = RUN/f'seed{seed}'
    logs = [json.loads(line) for line in (folder/'training_log.jsonl').read_text().splitlines()]
    assert [r['question_sha256'] for r in logs] == bank['question_sha256']
    summary = json.loads((folder/'training_summary.json').read_text())
    assert summary['shared_bank_sha256'] == bank['bank_sha256']
    assert summary['optimizer_steps'] == 600 and summary['frozen_references_and_features_unchanged']
    comp = np.load(folder/'final_components.npz')
    base, score, delta = comp['base'], comp['score'], comp['correction']
    ids = np.arange(len(base)); before = np.empty(len(base)); after = before.copy()
    before[np.lexsort((ids, -base))] = np.arange(1, len(base)+1)
    after[np.lexsort((ids, -score))] = np.arange(1, len(base)+1)
    update = logs[-1]['update']
    control = .5*(update['local_pair_loss']+update['global_pair_loss'])
    audit.append({'seed': seed, 'same_questions_verified': True,
        'optimizer_steps': summary['optimizer_steps'], 'max_final_window_correction': float(np.abs(delta).max()),
        'mean_absolute_rank_change_from_own_V101': float(np.mean(np.abs(after-before))),
        'own_old_new_rank_spearman': float(spearmanr(before, after).statistic),
        'last_control_loss_weighted': control,
        'last_own_reference_KL_weighted': .02*update['within_reference_KL'],
        'last_consensus_KL_weighted': .02*update['full_consensus_KL'],
        'last_delta_L2_weighted': .001*update['delta_l2']})
pd.DataFrame(audit).to_csv(OUT/'identity_and_common_bank_audit.csv', index=False, encoding='utf-8-sig')

lines = ['# V10.3五种子实验结论与共同题库核查', '',
         '日期2026-10-31。A/B、旧V10.1 R及所有缓存特征冻结，训练3140参数的零初始化增量头。没有新增数据、名单监督、TopK保护、按指标调权或种子筛选。', '',
         '## 1. 零修正精确恢复',
         '五个种子的逐节点原分数、全量顺序、五模型全量顺序和Top1—1000全部命中曲线均与V10.1一致。',
         f'零修正Top500/900/1000命中为{checks["zero_hits_500"]}/{checks["zero_hits_900"]}/{checks["zero_hits_1000"]}，后段均值{checks["zero_tail_precision"]:.2%}。',
         '使用了实际导出的末10周期平均分数，不把旧末次checkpoint误当原最终分数。名单仅在预检末尾核验零基线时读取，未传入建库或优化。', '',
         '## 2. 共同模拟题与冻结审计',
         f'五个学生逐周期问题哈希全部一致，题库SHA256：{bank["bank_sha256"]}。',
         f'题库共30周期，覆盖{bank["unique_candidate_RNAs"]}个不同RNA，唯一题库模拟动作调用{bank["unique_simulator_action_calls"]}次。物理建库一次，训练复用，不将同题复用当作五份独立模拟证据。',
         '每背景22个合法候选，12个共享候选按后续阶段轮换，所有共享对至少两个共同合法背景。评分背景沿用V10.1；模拟背景为全白及20/40/60/80%，各自缓存正确状态特征。',
         '全局损失直接作用于最终总分，预检独立更新使固定例子损失下降；五种子各600次优化，只更新增量参数。',
         f'原核心输入{preservation["old_files_unchanged"]}个文件哈希不变，旧R检查点及导出分数的额外哈希核对通过。', '',
         '## 3. 五模型固定主结果', '|方案|Top100|Top500|Top900|Top1000|后段平均Precision|', '|---|---:|---:|---:|---:|---:|']
for name in ['AB', 'V7', 'V9', 'V10.1', 'V10.2-LS', 'V10.3']:
    d = metrics[metrics.method == name].set_index('top_k')
    lines.append('|'+name+'|'+'|'.join(str(int(d.loc[k, 'hits'])) for k in [100, 500, 900, 1000])+
                 f'|{tail.loc[name,"precision_mean_500_1000"]:.2%}|')
new = tail.loc['V10.3']
lines += ['', f'HATZFS论文估读区间均值约{new.paper_precision_mean_estimate:.2%}。V10.3相差{new.mean_difference_pp:+.2f}个百分点，'
          f'501截点中高于估读参照{int(new.cutoffs_above_paper)}个，最差差值{new.minimum_difference_pp:+.2f}个百分点。',
          '论文曲线为外部估读参照，不是同网络同预算复跑输出。',
          '相对V10.1，Top500命中增加1个；Top900减少32个，Top1000减少21个，后段平均Precision减少约1.66个百分点。当前不替换V10.1。', '',
          '## 4. 五个种子的成绩', '|种子|Top500|Top900|Top1000|后段平均Precision|', '|---|---:|---:|---:|---:|']
for row in single[single.method == 'V10.3'].itertuples():
    lines.append(f'|{row.seed}|{row.hits_500}|{row.hits_900}|{row.hits_1000}|{row.precision_mean_500_1000:.2%}|')
lines += ['', '## 5. 稳定性与融合共识',
          '|方案|单模型均值 ± 种子标准差|去一种子四模型范围|全榜平均相关性|三模型以上Top1000共同命中|',
          '|---|---:|---:|---:|---:|']
for name in ['V10.1', 'V10.2-LS', 'V10.3']:
    s = single[single.method == name].precision_mean_500_1000
    l = loo[loo.method == name].precision_mean_500_1000
    corr = pairs[pairs.method == name].spearman_all_nodes.mean()
    supported = diagnostic.loc[name, 'known_at_least_three_1000']
    lines.append(f'|{name}|{s.mean():.2%} ± {s.std(ddof=1)*100:.2f}个百分点|{l.min():.2%}—{l.max():.2%}|{corr:.3f}|{int(supported)}|')
lines += ['', 'V10.3未实现预期的跨模型排名一致性改善。所有学生看到同题，并不足以保证在不同冻结表征及原分数基础上学出一致的全榜顺序。',
          '零修正恒等性仅保证训练起点；弱分布KL约束没有硬保证节点次序或命中数。训练后出现明显排名迁移，完整诊断见identity_and_common_bank_audit.csv。',
          '这些结果尚不能隔离归因于题库、表征、参考约束或控制目标中某单一模块。后续应优先检查模拟目标与原排序偏好的冲突、约束是否保护了相对次序以及未覆盖节点的外推，避免未经证据继续叠加模块。',
          '审计CSV列出损失项的数值，但仅凭损失数值大小不能推断梯度影响大小；本轮没有据此调权重。', '',
          '## 6. 保存',
          '- 代码及事前参数：experiments/v103_20261031/run_v103.py、实施参数.md。',
          '- 预检及原始题库：results/v103_20261031_preflight。',
          '- 五种子增量模型、冻结特征、日志与分数：results/v103_20261031_five_seeds。',
          '- 主辅助两种融合、指标、共识诊断：results/v103_20261031_comparison。',
          '- 图：pic and tab/Figure_V10_3_共识增量排序与稳定性_20261031.png/.pdf/.svg。',
          '所有旧版本和旧图保留。本轮没有额外训练或根据评价选择新的参数。']
text = '\n'.join(lines)+'\n'
(OUT/'实验结论与共同题库核查.md').write_text(text, encoding='utf-8')
target = ROOT/'docs/V10_3实验结论与共同题库核查_20261031.md'
assert not target.exists(); target.write_text(text, encoding='utf-8')
print(text)
