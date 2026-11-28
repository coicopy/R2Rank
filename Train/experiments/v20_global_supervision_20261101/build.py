"""V20 global-closure evidence with reachable common-background supplements.
No disease labels; old simulation, graph, scores and targets remain untouched.
"""
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import json,sys,time,hashlib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'experiments/v18_global_closure_20261101'))
from preflight import GlobalClosure,old,Data
sys.path.insert(0,str(R/'experiments/v12_20261101'))
import run_v12 as v12
O=R/'results/v20_global_supervision_20261101_bank';O.mkdir(exist_ok=False)
write=lambda p,v:p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
start=time.perf_counter();data=Data('cpu');sim=GlobalClosure(data.adjacency);adj=data.adjacency;types=data.true_types;n=data.nodes
path=R/'results/v104_20261031_preflight_verified/shared_bank/questions.jsonl';source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
original=[json.loads(line) for line in path.read_text().splitlines()]
source=R/'results/v18_global_closure_20261101_preflight/global_questions.jsonl'
records=[json.loads(line) for line in source.read_text().splitlines()]
contexts,_=old.make_shared_contexts(data);states={f'base{k}':sim.close(c['black'])[0] for k,c in enumerate(contexts)}
pool=pd.read_csv(R/'results/v12_20261101_five_seeds/full_pool.csv')
write(O/'protocol.json',{'version':'V20 global simulation target','labels_loaded':False,
 'rule':'global ZFS closure; same initial candidates and three old continuation plans; skip already controlled actions',
 'supplements':'random global-closure paths conditional on leaving all initial22 candidates white; new seeded paths, not unconditional iid samples',
 'coverage':'every original shared pair must have initial plus >=2 later common legal backgrounds; supplements until at least3',
 'target_coverage':'same original10673 weighted pair occurrences; same V12 grouped crossfit structural baseline and robust evidence formula',
 'architecture':'subsequent training retains V15 fixed features, gates and protections; only simulation targets change',
 'supplement_target':.20,'max_supplements_per_panel':2,'new_data':False,'source_bank_sha256':source_hash})

def support(rec,roots):
    valid=[set(v['root'] for v in c['roots']) for c in rec['contexts']]
    return min(sum(a in s and b in s for s in valid) for ix,a in enumerate(roots) for b in roots[ix+1:])

supplements=[]
for panel,(rec,orig) in enumerate(zip(records,original)):
    for c in rec['contexts']:c['state_key']=f"base{c['context_index']}"
    shared=orig['shared_roots'];protected=np.array(orig['contexts'][0]['roots'],int)
    assert set(shared)<=set(protected)
    count=0
    while support(rec,shared)<3:
        assert count<2
        rng=np.random.default_rng(np.random.SeedSequence([201101,panel,count]));black=np.zeros(n,bool);path_nodes=[];rejected=0
        for node in rng.permutation(n):
            if black[node] or node in protected:continue
            after=sim.select(black,int(node))
            if after[protected].any():rejected+=1;continue
            black=after;path_nodes.append(int(node))
            if black.mean()>=.20:break
        assert .17<=black.mean()<=.23 and not black[protected].any()
        assert all(not np.array_equal(black,states[c['state_key']]) for c in rec['contexts'])
        replay=np.zeros(n,bool)
        for node in path_nodes:
            assert not replay[node];replay=sim.select(replay,node)
        np.testing.assert_array_equal(replay,black)
        key=f'panel{panel}_supp{count}';states[key]=black
        plans=[v['planned'] for v in orig['contexts'][0]['baselines']]
        baselines=[sim.sequence(black,plan) for plan in plans];rows=[]
        for node in protected:
            first=sim.select(black,int(node));after=[sim.sequence(first,plan) for plan in plans]
            for aa,bb in zip(after,baselines):assert np.all(~bb|aa)
            delta=[int(aa.sum()-bb.sum()) for aa,bb in zip(after,baselines)];assert min(delta)>=0
            rows.append({'root':int(node),'gain1':int(first.sum()-black.sum()),'delta':delta})
        rec['contexts'].append({'context_index':len(rec['contexts']),'state_key':key,'plans':plans,'roots':rows})
        supplements.append({'panel':panel,'index':count,'state_key':key,'selected_path':path_nodes,'rejected_actions':rejected,
                            'controlled':int(black.sum()),'protected_candidates':protected.tolist()});count+=1
    if (panel+1)%100==0:print(json.dumps({'panels':panel+1,'supplemental_backgrounds':len(supplements)}),flush=True)
np.savez_compressed(O/'states.npz',**states)
(O/'questions.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n',encoding='utf-8')
write(O/'supplements.json',supplements)
# Fit structural expectations using the exact closed state of each observation.
fold=pd.read_csv(R/'results/v12_20261101_five_seeds/node_folds.csv').sort_values('node').fold.to_numpy()
X=[];Y=[];keys=[];cache={};lookup={}
for rec in records:
    for c in rec['contexts']:
        sk=c['state_key'];black=states[sk]
        if sk not in cache:
            white=adj@((~black)[:,None]*np.eye(3)[types]);continuous=np.c_[np.log1p(adj.sum(1)),np.log1p(white),np.full(n,black.mean())]
            onehot=np.eye(3)[types]
            cache[sk]=np.c_[continuous,continuous**2,onehot,(onehot[:,:,None]*continuous[:,None,:]).reshape(n,-1)]
        for row in c['roots']:
            node=row['root'];assert not black[node]
            for plan,delta in enumerate(row['delta']):
                keys.append((rec['panel']+1,c['context_index'],node,plan));X.append(cache[sk][node]);Y.append(np.arcsinh(delta))
X=np.array(X);Y=np.array(Y);keys=np.array(keys);z=np.empty(len(Y));audits=[]
for f in range(5):
    test=fold[keys[:,2]]==f;train=~test
    assert not set(keys[train,2])&set(keys[test,2])
    scaler=StandardScaler().fit(X[train]);model=Ridge(alpha=1.).fit(scaler.transform(X[train]),Y[train])
    scale=max(float(np.std(Y[train]-model.predict(scaler.transform(X[train])))),1e-6)
    z[test]=(Y[test]-model.predict(scaler.transform(X[test])))/scale
    audits.append({'fold':f,'train_nodes':len(set(keys[train,2])),'test_nodes':len(set(keys[test,2])),
                   'test_MSE':float(np.mean((Y[test]-model.predict(scaler.transform(X[test])))**2))})
    np.savez(O/f'baseline{f}.npz',mean=scaler.mean_,scale=scaler.scale_,coef=model.coef_,intercept=model.intercept_,residual_scale=scale)
lookup={tuple(key):value for key,value in zip(keys,z)};by_panel={r['panel']+1:r for r in records};rows=[]
for row in pool.itertuples():
    rec=by_panel[row.panel];values=[];indices=[]
    for c in rec['contexts']:
        index=c['context_index']
        if (row.panel,index,row.first,0) in lookup and (row.panel,index,row.second,0) in lookup:
            values.append(float(np.mean([np.tanh(lookup[(row.panel,index,row.first,p)]-lookup[(row.panel,index,row.second,p)]) for p in range(3)])))
            indices.append(index)
    assert indices[0]==0 and len(values)>=3
    target,reliability=v12.p.robust_target(values[0],values[1:])
    rows.append({'panel':row.panel,'first':row.first,'second':row.second,'target':target,'coefficient':row.coefficient,
                 'common_contexts':len(values),'reliability':reliability})
new=pd.DataFrame(rows);new.to_csv(O/'full_pool.csv',index=False)
active=new[abs(new.target)>1e-12];nodes=set(active['first'])|set(active['second']);coverage=[int((types[list(nodes)]==t).sum()) for t in range(3)]
assert all(a>=.8*b for a,b in zip(coverage,[596,72,2163]))
assert len(new)==10673 and new.common_contexts.min()>=3
assert source_hash==hashlib.sha256(path.read_bytes()).hexdigest()
report={'passed':True,'supplemental_backgrounds':len(supplements),'states':len(states),'original_pairs_retained':len(new),
 'minimum_common_contexts':int(new.common_contexts.min()),'nonzero_pairs':len(active),'nonzero_nodes':len(nodes),
 'type_coverage':coverage,'baseline_audits':audits,'raw_gain_nonnegative':True,'supplement_paths_replayed':True,
 'old_bank_unchanged':True,'labels_loaded':False,'new_global_closure_calls':sim.calls,'seconds':time.perf_counter()-start}
write(O/'checks.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
