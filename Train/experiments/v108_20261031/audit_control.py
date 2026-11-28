"""Post-training control replay and exported-score audit; no optimization."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from rna_controlrank.data import Data
from rna_controlrank.environment import Simulator
S=ROOT/'results/v108_20261031_five_seeds';O=ROOT/'results/v108_20261031_comparison';O.mkdir(exist_ok=True)
SEEDS=list(range(2026,2031));parts=[np.load(S/f'seed{s}/final_components.npz') for s in SEEDS]
base=parts[0]['base'];corrections=np.stack([p['correction'] for p in parts]);fused=base+corrections.mean(0)
old4=np.mean([np.load(ROOT/f'results/v107_20261031_five_seeds/seed{s}/final_components.npz')['correction'] for s in SEEDS],axis=0)+base
con=np.load(S/'ordinal_constraints.npz');a,b,lower=con['winner'],con['loser'],con['lower']
oldcon=np.load(ROOT/'results/v107_20261031_five_seeds/ordinal_constraints.npz')
for key in oldcon.files:np.testing.assert_array_equal(con[key],oldcon[key])
model_rows=[]
for seed,p in zip(SEEDS,parts):
    f=pd.read_csv(S/f'seed{seed}/rna_ranking.csv').sort_values('compact_id')
    np.testing.assert_allclose(f.ranking_score,p['score'],atol=1e-15,rtol=1e-15)
    np.testing.assert_array_equal(p['score'],p['base']+p['correction'])
    logs=pd.read_csv(S/f'seed{seed}/training_log.csv');assert len(logs)==600
    maximum=float(np.max(lower-p['score'][a]+p['score'][b]));assert maximum<=1e-10
    proj=np.load(S/f'seed{seed}/last_checkpoint_projection.npz')
    model_rows.append({'seed':seed,'max_constraint_violation':maximum,'protected_reversals':int(np.sum(p['score'][a]<=p['score'][b])),
        'mean_export_abs_delta':float(np.abs(p['correction']).mean()),
        'last_checkpoint_projection_changes_nodes':int(np.sum(np.abs(proj['raw_delta']-proj['projected_delta'])>1e-10)),
        'last_checkpoint_mean_projection_shift':float((proj['projected_delta']-proj['raw_delta']).mean()),
        'last_checkpoint_max_projection_shift':float(np.abs(proj['projected_delta']-proj['raw_delta']).max())})
pd.DataFrame(model_rows).to_csv(O/'export_and_projection_audit.csv',index=False)
pairs=pd.read_csv(ROOT/'results/v104_displacement_audit_20261031/soft_supervision_pairs_evaluation_annotated.csv',
                  usecols=['first','second','q_first','coefficient'])
i=pairs['first'].to_numpy();j=pairs['second'].to_numpy();q=pairs.q_first.to_numpy();direction=np.sign(q-.5)
agrees=(base[i]-base[j])*direction>0
semantic=[]
for name,score in [('V10.7',old4),('V10.8',fused)]:
    change=((score[i]-score[j])-(base[i]-base[j]))*direction
    shrinks=agrees&(change < -1e-10)
    semantic.append({'method':name,'same_direction_pairs':int(agrees.sum()),
       'actual_shrunk_same_direction_pairs':int(shrinks.sum()),
       'actual_shrink_fraction_within_same_direction':float(shrinks.sum()/agrees.sum()),
       'weighted_actual_shrink_fraction':float(np.sum(pairs.coefficient[shrinks])/np.sum(pairs.coefficient[agrees]))})
pd.DataFrame(semantic).to_csv(O/'actual_same_direction_margin_changes.csv',index=False)
# Exact fixed-rank N50 zero-forcing from all white for all students and both fusions.
data=Data('cpu');sim=Simulator(data);ids=np.arange(data.nodes);rows=[];traces=[]
for name,seed,score in [('V10.1','ensemble',base),('V10.7','ensemble',old4),('V10.8','ensemble',fused)]+[
        ('V10.8',str(s),p['score']) for s,p in zip(SEEDS,parts)]:
    black=np.zeros(data.nodes,bool);order=np.lexsort((ids,-score));steps=0
    for node in order:
        if black[node]:continue
        black,gain,done=sim.transition(black,int(node));steps+=1
        traces.append({'method':name,'seed':seed,'action':steps,'node':int(node),'gain':gain,'controlled':int(black.sum())})
        if done:break
    assert black.all()
    rows.append({'method':name,'seed':seed,'actions_to_full_control':steps,'mean_gain':data.nodes/steps})
    print(json.dumps(rows[-1]),flush=True)
assert rows[0]['actions_to_full_control']==2294 and rows[1]['actions_to_full_control']==2289
pd.DataFrame(rows).to_csv(O/'all_white_control_results.csv',index=False);pd.DataFrame(traces).to_csv(O/'all_white_control_trace.csv',index=False)
sources=json.loads((S/'frozen_sources.json').read_text())
assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in sources.items())
bank_hash=hashlib.sha256((S/'shared_bank/questions.jsonl').read_bytes()).hexdigest()
assert bank_hash==hashlib.sha256((ROOT/'results/v107_20261031_five_seeds/shared_bank/questions.jsonl').read_bytes()).hexdigest()
preserved=json.loads((ROOT/'experiments/v105_20261031/old_v104_hashes_before_training.json').read_text())
assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in preserved.items())
report={'passed':True,'A_B_old_R_and_scores_unchanged':len(sources),'old_V104_files_unchanged':len(preserved),
  'core_preservation':json.loads((S/'preservation_checks.json').read_text()),
  'same_bank_and_constraints_as_V104':True,'protected_pairs':len(a),'fused_max_constraint_violation':float(np.max(lower-fused[a]+fused[b])),
  'labels_used_in_training':False,'actual_pair_note':'direct target semantics do not guarantee every trained pair margin; shared head and protection couple outputs'}
(O/'audit_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(pd.DataFrame(semantic).to_string(index=False));print(json.dumps(report,ensure_ascii=False))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Times New Roman','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
total=[r['actions_to_full_control'] for r in rows[:3]]
axes[0].bar(['V10.1','V10.7','V10.8'],total,color=['#258D8B','#A7A9AC','#C95454'],width=.6)
for j,v in enumerate(total):axes[0].text(j,v+15,str(v),ha='center',fontsize=10)
axes[0].set(ylabel='Selected nodes to control all 3164 RNAs',ylim=(0,max(total)*1.12))
axes[1].scatter(SEEDS,[r['actions_to_full_control'] for r in rows[3:]],color='#C95454',label='V10.8 student')
axes[1].axhline(total[0],color='#258D8B',label='V10.1 consensus');axes[1].axhline(total[2],color='#C95454',ls='--',label='V10.8 consensus')
axes[1].set(xticks=SEEDS,xlabel='Incremental-training seed',ylabel='Selected nodes to control all RNAs');axes[1].legend(fontsize=8)
for ax,label in zip(axes,'AB'):ax.text(-.16,1.04,label,transform=ax.transAxes,fontweight='bold',fontsize=14)
fig.tight_layout();stem=ROOT/'pic and tab/Figure_V10_8_全白起点控制回放_20261031';fig.savefig(str(stem)+'.png',dpi=400,bbox_inches='tight');fig.savefig(str(stem)+'.svg',bbox_inches='tight');plt.close(fig)
