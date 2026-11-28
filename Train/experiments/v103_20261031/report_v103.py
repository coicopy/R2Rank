"""Fixed-protocol V10.1 evaluation, derived from verified V10 reporting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/v103_20261031_comparison'
OUT.mkdir(exist_ok=False)
NAMES = ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS', 'V10.3']
SEEDS = list(range(2026, 2031))
IDS = np.arange(3164)
K = np.arange(500, 1001)
tables, raw_scores, rank_scores = {}, {}, {}
paper = pd.read_csv(ROOT / 'results/literature_curve_comparison_20261030/curves_mean_sd.csv')
paper_h = paper[(paper.method == 'HATZFS') & (paper.scope == 'all')].sort_values('top_k')
reference = np.interp(K, paper_h.top_k, paper_h.mean_precision)

for name in NAMES:
    raw_values, rank_values = [], []
    for seed in SEEDS:
        if name == 'AB':
            path = ROOT / f'results/rankings/seed{seed}.csv'
        elif name == 'V10.3':
            path = ROOT / f'results/v103_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        elif name == 'V10.2-LS':
            path = ROOT / f'results/v102ls_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        elif name == 'V10.1':
            path = ROOT / f'results/v101_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        elif name in ['V9', 'V10']:
            path = ROOT / f'results/{name.lower()}_20261031_five_seeds/seed{seed}/rna_ranking.csv'
        else:
            suffix = 'three_seeds' if seed < 2029 else 'extra_two_seeds'
            path = ROOT / f'results/{name.lower()}_20261031_{suffix}/seed{seed}/rna_ranking.csv'
        frame = pd.read_csv(path).sort_values('compact_id').reset_index(drop=True)
        np.testing.assert_array_equal(frame.compact_id, IDS)
        tables[name, seed] = frame
        values = frame.ranking_score.to_numpy()
        assert np.isfinite(values).all()
        order = np.lexsort((IDS, -values))
        percentiles = np.empty(3164)
        percentiles[order] = np.linspace(1, 0, 3164)
        raw_values.append(values)
        rank_values.append(percentiles)
    raw_scores[name] = np.stack(raw_values)
    rank_scores[name] = np.stack(rank_values)

mapping = tables['AB', 2026]
y = mapping.known_label_evaluation_only.to_numpy()
types = mapping.rna_type.to_numpy()
assert y.sum() == 941
for frame in tables.values():
    np.testing.assert_array_equal(frame.known_label_evaluation_only, y)
    np.testing.assert_array_equal(frame.rna_name, mapping.rna_name)

curves, metrics, tails, singles, leaveout = [], [], [], [], []
for name in NAMES:
    values = rank_scores[name]
    for seed, v in zip(SEEDS, values):
        order = np.lexsort((IDS, -v))
        h = np.cumsum(y[order[:1000]])
        singles.append({'method': name, 'seed': seed,
                        'precision_mean_500_1000': float(np.mean(h[499:] / K)),
                        **{f'hits_{k}': int(h[k-1]) for k in [100, 500, 900, 1000]}})
    for aggregation, matrix in [('rank_percentile_mean', values), ('raw_score_mean', raw_scores[name])]:
        scores = matrix.mean(0)
        order = np.lexsort((IDS, -scores))
        ranking = mapping.iloc[order][['compact_id', 'raw_global_id', 'rna_type', 'rna_name']].copy()
        ranking.insert(0, 'rank', np.arange(1, 3165))
        ranking['score'] = scores[order]
        ranking['known_label_evaluation_only'] = y[order]
        ranking.to_csv(OUT / f'{name}_{aggregation}_ranking.csv', index=False, encoding='utf-8-sig')
        for scope, cap in [('all', 1000), ('lncrna', 200), ('mirna', 50), ('mrna', 700)]:
            subset = order if scope == 'all' else order[types[order] == scope]
            denominator = int(y.sum()) if scope == 'all' else int(y[types == scope].sum())
            for k, h in enumerate(np.cumsum(y[subset[:cap]]), 1):
                row = {'method': name, 'aggregation': aggregation, 'scope': scope, 'top_k': k,
                       'hits': int(h), 'precision': h/k, 'recall': h/denominator,
                       'f1': 2*h/(k+denominator)}
                curves.append(row)
                if (scope == 'all' and k in [100, 500, 900, 1000]) or k == cap:
                    metrics.append(row)
        h = np.cumsum(y[order[:1000]])
        delta = h[499:] / K - reference
        tails.append({'method': name, 'aggregation': aggregation,
                      'precision_mean_500_1000': float(np.mean(h[499:] / K)),
                      'paper_precision_mean_estimate': float(reference.mean()),
                      'mean_difference_pp': float(delta.mean()*100),
                      'minimum_difference_pp': float(delta.min()*100),
                      'cutoffs_above_paper': int((delta > 1e-12).sum()),
                      'cutoffs_tied_paper': int((abs(delta) <= 1e-12).sum()),
                      'cutoffs_total': len(K)})
    for j, seed in enumerate(SEEDS):
        score = np.delete(values, j, axis=0).mean(0)
        order = np.lexsort((IDS, -score))
        h = np.cumsum(y[order[:1000]])
        leaveout.append({'method': name, 'excluded_seed': seed, 'n_models': 4,
                         'precision_mean_500_1000': float(np.mean(h[499:] / K)),
                         'paper_difference_pp': float(100*np.mean(h[499:] / K-reference)),
                         'hits_1000': int(h[-1])})

curves = pd.DataFrame(curves)
metrics = pd.DataFrame(metrics)
tails = pd.DataFrame(tails)
singles = pd.DataFrame(singles)
leaveout = pd.DataFrame(leaveout)
single_summary = singles.groupby('method')[['precision_mean_500_1000', 'hits_500', 'hits_900', 'hits_1000']].agg(['mean', 'std', 'min', 'max'])
single_summary.columns = ['_'.join(column) for column in single_summary.columns]
single_summary = single_summary.reset_index()
paired = singles.pivot(index='seed', columns='method', values='precision_mean_500_1000')
for baseline in ['AB', 'V7', 'V8', 'V9', 'V10', 'V10.1', 'V10.2-LS']:
    paired[f'V10.3_minus_{baseline}_pp'] = 100*(paired['V10.3']-paired[baseline])

training, query_rows = [], []
shared_questions = {r['cycle']: r for r in [json.loads(line) for line in (ROOT/'results/v103_20261031_five_seeds/shared_bank/questions.jsonl').read_text(encoding='utf-8').splitlines()]}
for seed in SEEDS:
    folder = ROOT / f'results/v103_20261031_five_seeds/seed{seed}'
    summary = json.loads((folder / 'training_summary.json').read_text(encoding='utf-8'))
    training.append(summary)
    for line in (folder / 'training_log.jsonl').read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        target = shared_questions[record['cycle']]['global_supervision']
        support = np.asarray(target['common_contexts'])
        delta = np.asarray(target['difference'])
        reliability = np.asarray(target['reliability'])
        positive = delta > 1e-8
        query_rows.append({'seed': seed, 'cycle': record['cycle'],
                           'global_pairs': int(positive.sum()),
                           'mean_positive_reliability': float(reliability[positive].mean()) if positive.any() else 0.,
                           'mean_positive_common_contexts': float(support[positive].mean()) if positive.any() else 0.,
                           'all_contexts_pair_fraction': float((support == 5).mean()),
                           'simulation_calls': record['simulation_calls'],
                           **record['update']})

for filename, frame in [('curves.csv', curves), ('metrics.csv', metrics), ('tail_summary.csv', tails),
                        ('single_seed_metrics.csv', singles), ('single_seed_summary.csv', single_summary),
                        ('leave_one_seed_out.csv', leaveout), ('paired_seed_changes.csv', paired.reset_index()),
                        ('training_summary.csv', pd.DataFrame(training)), ('training_signal.csv', pd.DataFrame(query_rows))]:
    frame.to_csv(OUT / filename, index=False, encoding='utf-8-sig')

protocol = {'seeds': SEEDS, 'primary_interval': [500, 1000], 'cutoffs': 501,
            'primary_aggregation': 'equal mean of five model rank percentiles, unchanged from earlier pilots',
            'secondary_aggregation': 'equal arithmetic mean of raw scores; descriptive, not selected for superiority',
            'paper_aggregation': 'HATZFS page 6: mean node scores of five models per subgraph size',
            'reference': 'digitized estimates from published curves, not exact local rerun outputs',
            'single_seed_and_ensemble_metrics_separate': True,
            'leaveout_is_sensitivity_not_independent_replicates': True,
            'cumulative_K_not_independent_samples': True, 'known_labels_loaded_only_after_all_training': True}
(OUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')

primary = tails[tails.aggregation == 'rank_percentile_mean'].set_index('method')
main_metrics = metrics[(metrics.aggregation == 'rank_percentile_mean') & (metrics.scope == 'all')]
colors = {'AB': '#B69CBA', 'V7': '#D29157', 'V8': '#9C8A56', 'V9': '#9185B3',
          'V10': '#95A7B8', 'V10.1': '#D58B88', 'V10.2-LS': '#B78E6B', 'V10.3': '#C95454', 'HATZFS': '#258D8B', 'RDDriver': '#486CAA'}
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#BAC5CA',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig, axes = plt.subplots(2, 2, figsize=(13, 9.3))
fig.subplots_adjust(wspace=.32, hspace=.43, top=.87, bottom=.09, left=.09, right=.98)
for name in NAMES:
    d = curves[(curves.method == name) & (curves.aggregation == 'rank_percentile_mean') &
               (curves.scope == 'all') & curves.top_k.between(500, 1000)]
    width = 2.6 if name == 'V10.3' else 1.5
    axes[0, 0].plot(d.top_k, d.precision, color=colors[name], lw=width, label=name)
    axes[0, 1].plot(d.top_k, 100*(d.precision.to_numpy()-reference), color=colors[name], lw=width)
for name in ['HATZFS', 'RDDriver']:
    d = paper[(paper.method == name) & (paper.scope == 'all')].sort_values('top_k')
    axes[0, 0].plot(K, np.interp(K, d.top_k, d.mean_precision), color=colors[name], lw=1.7,
                    ls='--', label=f'{name} (paper estimate)')
axes[0, 0].set(xlim=(500, 1000), ylim=(.30, .55), xlabel='TopK RNAs', ylabel='Precision')
axes[0, 0].set_title('Five-model ranking performance', loc='left', fontweight='bold')
axes[0, 1].axhline(0, color=colors['HATZFS'], ls='--', lw=1.)
axes[0, 1].set(xlim=(500, 1000), xlabel='TopK RNAs', ylabel='Precision difference vs HATZFS (pp)')
axes[0, 1].set_title('Gap across the full late-ranking interval', loc='left', fontweight='bold')
for j, name in enumerate(NAMES):
    d = singles[singles.method == name]
    axes[1, 0].scatter(j+np.linspace(-.1, .1, 5), 100*d.precision_mean_500_1000,
                        color=colors[name], s=28, zorder=3)
    axes[1, 0].scatter(j, 100*d.precision_mean_500_1000.mean(), marker='D', s=65,
                        facecolors='white', edgecolors=colors[name], lw=1.7, zorder=4)
    d = leaveout[leaveout.method == name]
    axes[1, 1].scatter(j+np.linspace(-.1, .1, 5), 100*d.precision_mean_500_1000,
                        color=colors[name], s=28, zorder=3)
    axes[1, 1].scatter(j, 100*primary.loc[name, 'precision_mean_500_1000'], marker='*', s=145,
                        color=colors[name], edgecolors='#233541', lw=.5, zorder=4)
for ax in axes[1]:
    ax.axhline(100*reference.mean(), color=colors['HATZFS'], ls='--', lw=1.)
    ax.set_xticks(range(len(NAMES)), NAMES)
    ax.set_ylabel('Mean precision, Top500-1000 (%)')
axes[1, 0].set_title('Individual models across five seeds', loc='left', fontweight='bold')
axes[1, 1].set_title('Sensitivity to ensemble composition', loc='left', fontweight='bold')
for letter, ax in zip('ABCD', axes.flat):
    ax.grid(color='#E9EEF2', lw=.6, axis='y' if letter in 'CD' else 'both')
    ax.text(-.13, 1.08, letter, transform=ax.transAxes, fontsize=18, fontweight='bold')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=5, loc='upper center', bbox_to_anchor=(.53, .985), frameon=False)
stem = ROOT / 'pic and tab/Figure_V10_3_共识增量排序与稳定性_20261031'
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(str(stem)+'.'+ext, dpi=400, bbox_inches='tight', pad_inches=.2)
plt.close(fig)

lines = ['# V10.3 五种子冻结测试结果', '',
         'V10.3冻结A/B与旧V10.1 R，以原全量导出分数加零初始化增量头生成新评分。预检精确恢复原榜后，五个学生使用相同模拟题训练；模拟状态与出榜状态单独缓存。没有新增数据或指标特定调权。', '',
         '## 五模型主汇总：固定排名百分位平均',
         '|方案|Top100|Top500|Top900|Top1000|后段平均Precision|相对HATZFS估读均值差（百分点）|高于参照的截点数|',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
for name in NAMES:
    d = main_metrics[main_metrics.method == name].set_index('top_k')
    t = primary.loc[name]
    lines.append('|'+name+'|'+'|'.join(str(int(d.loc[k, 'hits'])) for k in [100, 500, 900, 1000])+
                 f'|{t.precision_mean_500_1000:.2%}|{t.mean_difference_pp:+.2f}|{int(t.cutoffs_above_paper)}/501|')
lines += ['', 'HATZFS整段原图估读均值约'+f'{reference.mean():.2%}'+
          '，并非同网络运行输出。高于参照截点数不是独立重复次数。', '',
          '## 单模型和融合稳定性',
          '|方案|单模型后段均值 ± 种子标准差|去一种子后的四模型范围|', '|---|---:|---:|']
for name in NAMES:
    s = singles[singles.method == name].precision_mean_500_1000
    l = leaveout[leaveout.method == name].precision_mean_500_1000
    lines.append(f'|{name}|{s.mean():.2%} ± {s.std(ddof=1)*100:.2f}个百分点|{l.min():.2%}—{l.max():.2%}|')
lines += ['', '## 五个V10.3种子', '|种子|Top500|Top900|Top1000|后段平均Precision|', '|---|---:|---:|---:|---:|']
for row in singles[singles.method == 'V10.3'].itertuples():
    lines.append(f'|{row.seed}|{row.hits_500}|{row.hits_900}|{row.hits_1000}|{row.precision_mean_500_1000:.2%}|')
lines += ['', '## 与HATZFS汇总方式的区别',
          'HATZFS原文第6页3.3节说明每种子图大小训练五个模型，并平均节点评分生成最终排名。',
          '本阶段主结果沿用排名百分位等权融合，另列原始分数算术平均作为固定的辅助汇总；不能将二者称为完全相同。辅助汇总结果均保存在metrics.csv与tail_summary.csv，不根据哪种更高来更换主结果。',
          '', '## 图注',
          'A：五模型固定排名百分位融合，展示Top500—1000 Precision。HATZFS和RDDriver虚线为原图估读。',
          'B：相同区间内相对HATZFS文献曲线估读的Precision差，零线以上表示该截点高于参照。',
          'C：五个点代表五种子各自单模型的区间平均Precision，空心菱形为五种子均值。',
          'D：圆点为每次去掉一个种子的四模型融合，星号为完整五模型融合。圆点不是独立验证集。',
          'C/D虚线均为HATZFS文献曲线的区间均值。图片由Python/Matplotlib生成，Times New Roman；标题及说明保存在本文档，不加图片总标题或页脚段落。',
          '', '## 训练与检查',
          '新增全局损失对最终导出总分有非零梯度，固定搜索例子上的单独优化使该损失下降。小例子、背景重放、候选跳过、A/B冻结及旧输入哈希检查通过。',
          f'本轮五种子排序训练循环合计{sum(t["seconds"] for t in training)/60:.2f}分钟，不含此前A/B训练、加载、背景准备、评价及绘图。',
          'V10.3训练预算和最终公式在实施参数.md中预先固定；共同题库只建一次，五个学生复用相同问题。全局模拟监督对应控制贡献，不是直接的疾病关联标签。']
(OUT / '结果与图注.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(main_metrics.pivot(index='method', columns='top_k', values='hits').to_string())
print(primary.to_json(orient='index'))
print(singles[singles.method == 'V10.3'].to_string(index=False))
