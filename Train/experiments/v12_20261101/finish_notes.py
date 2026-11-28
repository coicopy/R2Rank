from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'results/v12_20261101_comparison'
budget=pd.read_csv(O/'training_budget.csv');control=pd.read_csv(O/'all_white_control_results.csv')
notes='''

## 本轮判断与下一步

V12融合Top1000达到426，比V10.1增加9；五个增量学生为423/429/425/426/428，均高于旧融合417。后段均值44.8503%对旧44.8703%，只低0.01995个百分点，较V11的43.8915%提高0.9588个百分点。Top100恢复83；Top500和Top900各少4个。501个后段截点174个提高、57个持平、270个下降，未实现整段保住或全面超越论文。论文估读Top1000约436，当前仍差约10个。

五学生后段标准差0.0846个百分点、留一融合44.8137%—44.8866%；这是冻结老师后的稳定性。全白控制融合2294与V10.1一致。下一步适合分析新增9个净命中与500/900处流失是否来自相同或不同证据，特别检查基线较弱的第0折及跨折残差可比性；不能直接按已知身份把节点调回来。

实际训练每步记录的KL最大值均低于0.00480，预算为0.00937。因此约束实现与活跃边界测试有效，但本次实际更新没有触及该边界，不应把识别收益归因于预算裁剪。新的条件优势与旧分差结合目标是候选解释，尚未单独验证各项贡献。

最终报告的80.84秒是成功五种子训练进程，包含交叉拟合和冻结特征准备，不含预检、停止归档的宽预算尝试、旧HGT/PPO预训练及后续评价。宽预算尝试在2026种子完成后被停止，未进行疾病名单评价。全部尝试记录保留。表中37968000次为每步日志一次保序配对统计，前向计算和边界检查可能重复使用这些对，不能将其称为整个程序的全部底层比较调用数。
'''
doc=R/'docs/V12结构条件化控制优势五种子结论_20261101.md';doc.write_text(doc.read_text(encoding='utf-8')+notes,encoding='utf-8')
plt.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,3.6));colors=['#258D8B','#C95454']
axes[0].bar(['V10.1','V12'],[2294,2294],color=colors,width=.5)
for k in range(2):axes[0].text(k,2310,'2294',ha='center')
axes[0].set(ylabel='Actions to control all 3164 RNAs',ylim=(0,2550))
rows=control[control.seed!='ensemble'];axes[1].scatter(rows.seed.astype(int),rows.actions_to_full_control,color=colors[1]);axes[1].axhline(2294,color=colors[0],ls='--',label='V10.1 / V12 consensus');axes[1].set(xticks=range(2026,2031),xlabel='Incremental-training seed',ylabel='Actions to full control');axes[1].legend(fontsize=8)
for ax,c in zip(axes,'AB'):ax.text(-.13,1.03,c,transform=ax.transAxes,fontsize=14,fontweight='bold')
fig.tight_layout();stem=R/'pic and tab/Figure_V12_全白起点控制回放_20261101';fig.savefig(str(stem)+'.png',dpi=400,bbox_inches='tight');fig.savefig(str(stem)+'.svg',bbox_inches='tight')
