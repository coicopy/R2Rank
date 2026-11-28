"""Unsupervised global zero-forcing mechanism audit. No biomarker evaluation.
The historical local simulator is preserved, not silently replaced.
"""
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from collections import deque
import sys,json,time,hashlib
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'experiments/v103_20261031'))
import run_v103 as old
from rna_controlrank.data import Data
from rna_controlrank.environment import Simulator

class GlobalClosure:
    def __init__(self,adj):
        self.adj=csr_matrix(adj,dtype=np.int32);self.neighbors=[self.adj.indices[self.adj.indptr[i]:self.adj.indptr[i+1]] for i in range(len(adj))]
        self.calls=0
    def close(self,black,reverse=False):
        self.calls+=1;black=black.copy();white=np.asarray(self.adj@(~black).astype(np.int32)).ravel()
        eligible=np.flatnonzero(black&(white==1));queue=deque(eligible[::-1] if reverse else eligible);witness=[]
        while queue:
            source=int(queue.popleft())
            if not black[source] or white[source]!=1:continue
            choices=self.neighbors[source][~black[self.neighbors[source]]];assert len(choices)==1
            target=int(choices[0]);black[target]=True;witness.append((source,target))
            affected=self.neighbors[target];white[affected]-=1
            queue.extend(affected[black[affected]&(white[affected]==1)].tolist())
            if white[target]==1:queue.append(target)
        assert not np.any(black&(np.asarray(self.adj@(~black).astype(np.int32)).ravel()==1))
        return black,witness
    def select(self,black,node):
        start=black.copy();start[int(node)]=True;return self.close(start)[0]
    def sequence(self,black,plan):
        state=black.copy()
        for node in plan:
            if not state[node]:state=self.select(state,node)
        return state

def reference(adj,black):
    black=black.copy()
    while True:
        white=adj&(~black)[None,:];sources=np.flatnonzero(black&(white.sum(1)==1))
        if not len(sources):return black
        black[white[sources].argmax(1)]=True

def main():
    O=R/'results/v18_global_closure_20261101_preflight';O.mkdir(exist_ok=False)
    write=lambda path,value:path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    protocol={'version':'V18 mechanism preflight','network':'unchanged 3164-node graph',
        'new_rule':'after every selected node, all globally eligible black sources force their sole white neighbor until closure',
        'comparisons':'same stored candidate/continuation sets, historical backgrounds normalized to global closure; newly black roots skipped',
        'missing':'invalid roots absent, not assigned zero gain','counterfactual':'closure(B union {root} union plan) minus closure(B union plan)',
        'frozen':'old environment, policies, rankings, network, evaluation labels',
        'labels_loaded':False,'new_model_training':False,'check_order_invariance':True,
        'caution':'a changed environment; control action counts not directly equivalent to old local scope'}
    write(O/'protocol.json',protocol);start=time.perf_counter();rng=np.random.default_rng(181101)
    checks=0
    for _ in range(100):
        n=8;tri=np.triu(rng.random((n,n))<.3,1);adj=tri|tri.T;sim=GlobalClosure(adj)
        b=rng.random(n)<.5;a,w=sim.close(b);rev,_=sim.close(b,True)
        np.testing.assert_array_equal(a,reference(adj,b));np.testing.assert_array_equal(a,rev)
        np.testing.assert_array_equal(sim.close(a)[0],a)
        sup=b|(rng.random(n)<.3);assert np.all(~a|sim.close(sup)[0])
        for source,target in w:
            assert b[source] and not b[target] and (adj[source]&~b).sum()==1;b[target]=True
        checks+=1
    data=Data('cpu');global_sim=GlobalClosure(data.adjacency);local_sim=Simulator(data)
    contexts,_=old.make_shared_contexts(data);normalized=[];background=[]
    for k,context in enumerate(contexts):
        closed,w=global_sim.close(context['black']);normalized.append(closed)
        np.testing.assert_array_equal(closed,global_sim.close(context['black'],True)[0])
        background.append({'context':k,'old_controlled':int(context['black'].sum()),'global_closed_controlled':int(closed.sum()),
            'extra_forced_without_new_selection':len(w),'terminal':bool(closed.all())})
    pd.DataFrame(background).to_csv(O/'background_closure.csv',index=False)
    path=R/'results/v104_20261031_preflight_verified/shared_bank/questions.jsonl';source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    records=[json.loads(line) for line in path.read_text().splitlines()];rows=[];new_records=[];old_negative=0;dominance=0
    legal_roots=set();active_roots=set();common={};new_negative=0;dependent=0;observations=0;changed=0
    for panel,rec in enumerate(records):
        output={'panel':panel,'contexts':[]}
        for c in rec['contexts']:
            k=c['context_index'];original=contexts[k]['black'];black=normalized[k]
            assert old.array_hash(original)==c['state_sha256']
            plans=[v['planned'] for v in c['baselines']]
            baselines=[global_sim.sequence(black,plan) for plan in plans]
            values=[];root_records=[]
            for row in c['results']:
                node=row['root'];old_gain=np.array([case['delta'] for case in row['cases']]);old_negative+=int((old_gain<0).sum())
                if black[node]:
                    rows.append({'panel':panel,'context':k,'node':node,'legal':False});continue
                legal_roots.add(node);first=global_sim.select(black,node)
                legacy,_,_=local_sim.transition(original,node);assert np.all(~legacy|first);dominance+=1
                outcomes=[global_sim.sequence(first,plan) for plan in plans]
                for after,baseline in zip(outcomes,baselines):assert np.all(~baseline|after)
                gain=np.array([int(after.sum())-int(b.sum()) for after,b in zip(outcomes,baselines)])
                new_negative+=int((gain<0).sum());observations+=3;changed+=int((gain!=old_gain).sum())
                immediate=int(first.sum()-black.sum());dependent+=int(np.any(gain!=immediate))
                values.append((node,gain));common[(panel,k,node)]=True
                root_records.append({'root':node,'gain1':immediate,'delta':gain.tolist()})
                rows.append({'panel':panel,'context':k,'node':node,'legal':True,'gain1':immediate,
                             'mean_delta':float(gain.mean()),'old_mean_delta':float(old_gain.mean())})
            for u,(node,gain) in enumerate(values):
                if any(np.any(gain!=other) for _,other in values):active_roots.add(node)
            output['contexts'].append({'context_index':k,'roots':root_records,'plans':plans})
        new_records.append(output)
        if (panel+1)%100==0:print(json.dumps({'panels':panel+1,'seconds':time.perf_counter()-start}),flush=True)
    pd.DataFrame(rows).to_csv(O/'candidate_audit.csv',index=False)
    (O/'global_questions.jsonl').write_text('\n'.join(json.dumps(r) for r in new_records)+'\n',encoding='utf-8')
    parts=[np.load(R/f'results/v15_20261101_five_seeds/seed{s}/final_components.npz') for s in range(2026,2031)]
    score=parts[0]['base']+np.mean([p['correction'] for p in parts],0);order=np.lexsort((np.arange(data.nodes),-score))
    black=np.zeros(data.nodes,bool);calls=0
    for node in order:
        if black[node]:continue
        black=global_sim.select(black,int(node));calls+=1
        if black.all():break
    assert black.all()
    shared_support=[]
    for panel,rec in enumerate(records):
        for u,node in enumerate(rec['shared_roots']):
            for other in rec['shared_roots'][u+1:]:
                shared_support.append(sum((panel,k,node) in common and (panel,k,other) in common for k in range(5)))
    report={'new_environment_semantics_checked':True,'small_graph_reference_checks':checks,'source_bank_unchanged':source_hash==hashlib.sha256(path.read_bytes()).hexdigest(),
        'contexts':background,'legal_root_observations':int(pd.DataFrame(rows).legal.sum()),'unique_legal_nodes':len(legal_roots),
        'nodes_in_contexts_with_nonidentical_gains':len(active_roots),
        'legal_type_coverage':[int((data.true_types[list(legal_roots)]==t).sum()) for t in range(3)],
        'old_negative_cases':old_negative,'global_negative_cases':new_negative,'candidate_plan_cases':observations,
        'cases_changed_from_local':changed,'continuation_dependent_root_observations':dependent,
        'global_closure_calls':global_sim.calls,'local_dominance_checks':dominance,
        'shared_pair_common_contexts_min':min(shared_support),'shared_pairs_with_at_least_two_contexts':int((np.array(shared_support)>=2).sum()),
        'shared_pairs_total':len(shared_support),'same_V15_order_global_control_actions':calls,
        'same_V15_order_previous_local_control_actions':2295,'new_ranking_trained':False,'labels_loaded':False,
        'seconds':time.perf_counter()-start}
    assert new_negative==0
    write(O/'summary.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
