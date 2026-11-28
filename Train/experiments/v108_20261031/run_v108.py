"""V10.8 frozen consensus base, soft simulation preferences, checked ordinal constraints.
Evaluation labels are imported only in the separate reporting program.
"""
from pathlib import Path
import argparse, copy, json, sys, time
import numpy as np
import torch
from joint_layer import JointProjector
from full_pool import pack_pool,value as full_value,equivalence
from scipy.sparse.csgraph import connected_components
import scipy.sparse as sp
GROUP_LABELS=None
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/v103_20261031'))
import run_v103 as old
ROOT=old.ROOT
SEEDS=old.SEEDS
CONFIG={'version':'V10.8','panels':300,'cycles':30,'updates_per_panel':2,'last_window':10,
 'lr':3e-4,'bank_seed':1031031,'protection_tolerance':1e-12,'max_backtracks':24,
 'reference':'exact V10.1 five-model mean rank percentile',
 'fusion':'reference + equal mean of five residuals; no second rank-percentile transform',
 'soft_target':'weighted wins + half ties; initial half, legal later contexts share half',
 'contradictory_mean_vs_win_frequency':'abstain',
 'ordinal_pairs':'whole-list strides 1,2,4,...2048; unanimous old direction; minimum old positive gap',
 'release_protection':'opposite simulation direction, at least two non-tied later backgrounds, no opposite common-background mean',
 'gate':'node participates in non-neutral global soft evidence on >=2 legal backgrounds',
 'local_loss_on_final_ranker':False,'new_PPO_updates':0,'labels_in_training':False,
 'extra_data':False,'delta_l2':.001,'checkpoint_choice':'last-ten-cycle mean; no metric selection'}
CONFIG['constraint_implementation']='unchanged V10.4 differentiable topological min/max layer'
CONFIG['supervision']='Huber((delta_i-delta_j)/std(P0), 2*q-1), transition=1; same active pairs and grouping'
CONFIG['labels_used_for_training_or_preflight']=False
CONFIG['constraint_implementation']='Joint Euclidean QP: 53 evidence group zero means, fixed zeros, unchanged ordinal bounds'
CONFIG['protection_tolerance']=1e-10
CONFIG['joint_tolerance']=1e-10
CONFIG['reliability_rule']='e=.5*initial_e+.5*r*mean(later_e); r=leave-one-later-out same-sign fraction; single later=>0'
CONFIG['active_graph']='unchanged original 10673 pairs, including neutral revised targets; 53 components'
CONFIG['new_validation_backgrounds_used_in_training']=False
CONFIG['training_mode']='600 full-pool updates; exact mean of original panel objectives'
CONFIG['pair_occurrences_per_update']=10673
CONFIG['pair_occurrences_per_seed']=6403800
CONFIG['panel_pass_equivalents']=600
CONFIG['same_pair_access_budget_as_V107']=False
CONFIG['solver']='OSQP 1.1.3 sparse QP + implicit active-set derivative; degenerate ties use generalized derivative'

def save(path,value):old.write_json(path,value)
def emit(value):print(json.dumps(value,ensure_ascii=False),flush=True)

def soft_targets(records):
    mask=np.zeros(3164,bool); releases=set(); examples=[]
    for rec in records:
        roots=rec['shared_roots'];n=len(roots);case=np.full((5,n,3),np.nan);valid=np.zeros((5,n),bool)
        for c in rec['contexts']:
            lookup={r['root']:r for r in c['results']}
            for i,node in enumerate(roots):
                if node in lookup:
                    valid[c['context_index'],i]=True
                    case[c['context_index'],i]=[r['delta'] for r in lookup[node]['cases']]
        q=np.full((n,n),.5); active=np.zeros((n,n),bool)
        for i in range(n):
            for j in range(i+1,n):
                ok=valid[:,i]&valid[:,j];idx=np.flatnonzero(ok);assert len(idx)>=2
                d=case[ok,i]-case[ok,j];w=np.array([.5 if k==0 else .5/(len(idx)-1) for k in idx])
                value=float(np.sum(w*((d>0).mean(1)+.5*(d==0).mean(1))))
                mean=float(np.sum(w*d.mean(1)));q[i,j]=value;q[j,i]=1-value
                if (value-.5)*mean>1e-10:
                    active[i,j]=True;mask[roots[i]]=True;mask[roots[j]]=True
                for sign in [1,-1]:
                    dd=sign*d.mean(1)
                    if (dd>=-1e-10).all() and np.sum((idx>0)&(dd>1e-10))>=2:
                        releases.add((roots[i],roots[j]) if sign==1 else (roots[j],roots[i]))
        examples.append({'roots':roots,'q':q,'active':active})
    return examples,mask,releases


def robust_target(initial,later):
    initial=float(initial);later=list(map(float,later))
    assert -1-1e-12<=initial<=1+1e-12 and later
    mean=float(np.mean(later));votes=[]
    for k in range(len(later)):
        rest=later[:k]+later[k+1:]
        leave=float(np.mean(rest)) if rest else 0.
        votes.append(leave*mean>1e-12)
    reliability=float(np.mean(votes)) if abs(mean)>1e-12 else 0.
    return .5*initial+.5*reliability*mean,reliability

def reliability_targets(records,examples):
    rows=[]
    for record,example in zip(records,examples):
        roots=example['roots'];lookup=[{r['root']:np.array([v['delta'] for v in r['cases']]) for r in c['results']} for c in record['contexts']]
        original=example['q'].copy();q=np.full_like(original,.5)
        for i,j in zip(*np.where(example['active'])):
            a,b=roots[i],roots[j]
            differences={k:m[a]-m[b] for k,m in enumerate(lookup) if a in m and b in m}
            sign_e={k:float(2*((v>0).mean()+.5*(v==0).mean())-1) for k,v in differences.items()}
            initial=sign_e[0];later=[v for k,v in sign_e.items() if k>0]
            target,reliability=robust_target(initial,later)
            q[i,j]=.5*(target+1);q[j,i]=.5*(1-target)
            rows.append({'panel':record['cycle'],'first':a,'second':b,'old_e':float(2*original[i,j]-1),
                'initial_e':initial,'later_e':float(np.mean(later)),'later_count':len(later),
                'reliability':reliability,'new_e':target})
        example['q']=q
    return rows

def reliability_semantics(out):
    tests=[(.8,[1.]),(.8,[.8,.8]),(0.,[1.,-1.]),(0.,[-1.,-1.]),(.8,[0.,0.])];rows=[]
    for initial,later in tests:
        target,r=robust_target(initial,later);opposite,rr=robust_target(-initial,[-v for v in later])
        assert 0<=r<=1 and abs(target+opposite)<1e-12 and r==rr
        assert abs((target-.5*r*np.mean(later))-.5*initial)<1e-12
        if len(later)==1:assert r==0 and target==.5*initial
        rows.append({'initial':initial,'later':later,'r':r,'target':target})
    save(out/'reliability_semantics.json',{'passed':True,'initial_half_preserved':True,'only_later_is_shrunk':True,'antisymmetric':True,'tests':rows})

class Ranker(torch.nn.Module):
    def __init__(self,legacy,teacher,gate):
        super().__init__();self.device=legacy.graph.device
        self.register_buffer('features',legacy.score_features.clone().detach(),persistent=False)
        self.register_buffer('valid',legacy.score_valid.clone(),persistent=False)
        self.register_buffer('base',torch.tensor(teacher,device=self.device,dtype=torch.float64))
        self.register_buffer('gate',torch.tensor(gate,device=self.device,dtype=torch.float64))
        self.scale=float(np.std(teacher));old.harness.seed_all(legacy.seed)
        self.head=torch.nn.Sequential(torch.nn.Linear(47,64),torch.nn.GELU(),torch.nn.Linear(64,1)).to(self.device)
        torch.nn.init.zeros_(self.head[-1].weight);torch.nn.init.zeros_(self.head[-1].bias)
    def configure_projection(self,con):
        self.projector=JointProjector(self.base.cpu().numpy(),self.gate.cpu().numpy(),GROUP_LABELS,
            tuple(x.cpu().numpy() for x in con))
        self.projected_base=self.base.detach().clone()
    def project(self,raw):
        return self.base+self.projector(raw-self.base)
    def forward(self):
        raw=self.head(self.features).squeeze(-1).double()
        count=self.valid[1:].sum(0)
        later=(raw[1:]*self.valid[1:]).sum(0)/count.clamp_min(1)
        delta=self.scale*(.5*raw[0]+.5*later)*self.gate
        projected=self.project(self.base+delta)-self.projected_base
        return self.base+projected,projected

def constraints(teacher,old_scores,releases,device):
    n=len(teacher);order=np.lexsort((np.arange(n),-teacher));r=[];l=[];lower=[];removed=0
    ranks=np.stack([np.argsort(np.argsort(-s,kind='stable'),kind='stable') for s in old_scores])
    p=np.linspace(1,0,n)[ranks]
    for stride in [2**i for i in range(12)]:
        for i,j in zip(order[:-stride],order[stride:]):
            dif=p[:,i]-p[:,j]
            if np.min(dif)>1e-12:
                if (int(j),int(i)) in releases:removed+=1;continue
                r.append(i);l.append(j);lower.append(float(dif.min()))
    return (torch.tensor(r,device=device),torch.tensor(l,device=device),
            torch.tensor(lower,device=device,dtype=torch.float64)),removed

def violation(score,con):
    a,b,lower=con
    return float((lower-score[a]+score[b]).max().detach()) if len(a) else 0.

def panel_loss(net,e,types):
    score,delta=net();roots=torch.tensor(e['roots'],device=net.device)
    q=torch.tensor(e['q'],device=net.device,dtype=torch.float64)
    active=torch.tensor(e['active'],device=net.device);kind=types[roots]
    change=(delta[roots,None]-delta[None,roots])/net.scale
    losses=torch.nn.functional.huber_loss(change,2*q-1,reduction='none',delta=1.)
    same=[];cross=[]
    for a in range(3):
        for b in range(3):
            pick=active&(kind[:,None]==a)&(kind[None,:]==b)
            if pick.any():(same if a==b else cross).append(losses[pick].mean())
    zero=score.sum()*0
    return (torch.stack(same).mean() if same else zero)+.5*(torch.stack(cross).mean() if cross else zero)+.001*(delta/net.scale).square().mean()

def loss_fn(net,e,types):
    return full_value(net()[1],net.scale,net.pool)

def step(net,optimizer,e,types,con):
    params=list(net.parameters());loss=loss_fn(net,e,types)
    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.)
    optimizer.step()
    with torch.no_grad():v=violation(net()[0],con)
    assert v<=CONFIG['protection_tolerance']
    return {'loss':float(loss.detach()),'accepted':True,'step_fraction':1.,'violation':v}

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--mode',choices=['check','train'],required=True);pa.add_argument('--out',type=Path,required=True);args=pa.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);run_start=time.perf_counter()
    before=old.harness.preserved_hashes();save(out/'protocol.json',{**CONFIG,'mode':args.mode,'script_sha256':old.sha(__file__)})
    graph=old.FullGraph(old.Data('cuda:0' if torch.cuda.is_available() else 'cpu'))
    old.CONFIG['cycles']=300
    counts=np.zeros(graph.data.nodes,int)
    def rotating(data,adj,black,order,seed):
        legal=np.flatnonzero(~black);rng=np.random.default_rng(seed);tie=rng.random(data.nodes)
        chosen=legal[np.lexsort((tie[legal],counts[legal]))][:12]
        counts[chosen]+=1;return chosen.tolist()
    old.shared_roots=rotating
    def refill(data,adj,black,order,shared,seed):
        retained=[n for n in shared if not black[n]];pool=~black.copy();pool[shared]=False
        proposed=old.stratified_roots(data,adj,black,order,pool,seed)
        roots=(retained+proposed)[:22]
        assert len(roots)==22 and len(set(roots))==22 and not black[roots].any()
        return roots,retained
    old.previous.context_candidates=refill
    bank_source=ROOT/'results/v104_20261031_preflight_verified/shared_bank'
    if args.mode=='train':assert json.loads((ROOT/'results/v108_20261031_preflight/preflight_checks.json').read_text())['passed']
    prepared=old.prepare(graph,out,bank_source)
    legacy,records,bank,frozen,scores,orders,sources=prepared
    teacher,_=old.fuse(list(scores.values()));examples,gate,releases=soft_targets(records)
    target_rows=reliability_targets(records,examples);reliability_semantics(out)
    old.pd.DataFrame(target_rows).to_csv(out/'reliability_targets.csv',index=False)
    assert len(target_rows)==10673
    assert sum(abs(x['new_e'])>1e-12 for x in target_rows)==8306
    assert all(abs(x['new_e']-(.5*x['initial_e']+.5*x['reliability']*x['later_e']))<1e-12 for x in target_rows)
    save(out/'target_audit.json',{'active_comparisons':len(target_rows),'nonzero_targets':8306,'neutral_targets':2367,'original_graph_retained':True,'validation_states_used':False})
    global GROUP_LABELS
    first=[];second=[]
    for e in examples:
        roots=np.array(e['roots']);ii,jj=np.where(e['active']);first.extend(roots[ii]);second.extend(roots[jj])
    edge=sp.coo_matrix((np.ones(len(first)*2),(np.r_[first,second],np.r_[second,first])),shape=(len(teacher),len(teacher))).tocsr()
    _,GROUP_LABELS=connected_components(edge,directed=False)
    save(out/'evidence_components.json',{'labels':GROUP_LABELS.tolist(),'evidence_group_count':len(np.unique(GROUP_LABELS[gate]))})
    assert len(np.unique(GROUP_LABELS[gate]))==53
    con,removed=constraints(teacher,list(scores.values()),releases,graph.device)
    nets={s:Ranker(legacy[s],teacher,gate) for s in SEEDS};types=torch.tensor(graph.data.true_types,device=graph.device)
    for net in nets.values():
        net.configure_projection(con);net.pool=pack_pool(examples,types,graph.device)
        assert len(net.pool['target'])==10673
    pool=nets[2026].pool
    old.pd.DataFrame({'first':pool['first'].cpu().numpy(),'second':pool['second'].cpu().numpy(),'target':pool['target'].cpu().numpy(),'coefficient':pool['weight'].cpu().numpy(),'panel':pool['panel']}).to_csv(out/'full_pool.csv',index=False)
    preparation_seconds=time.perf_counter()-run_start
    save(out/'evidence_audit.json',{'panels':len(records),'simulation_calls':bank['unique_simulator_action_calls'],
        'shared_candidate_nodes':len(set(n for r in records for n in r['shared_roots'])),
        'directional_evidence_nodes':int(gate.sum()),'protected_pairs':len(con[0]),'released_pairs':removed,
        'soft_comparisons':sum(int(e['active'].sum()) for e in examples),'bank_sha256':bank['bank_sha256']})
    np.savez(out/'ordinal_constraints.npz',winner=con[0].cpu(),loser=con[1].cpu(),lower=con[2].cpu(),gate=gate,base=teacher)
    for net in nets.values():
        np.testing.assert_array_equal(net()[0].detach().cpu(),teacher)
        assert violation(net()[0],con)<=1e-10
    if args.mode=='check':
        equivalence_before=equivalence(nets[2026],examples,types,panel_loss)
        semantic=[]
        for q in [.5,.625,.9,.25]:
            x=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
            synthetic=torch.nn.functional.huber_loss(x,torch.tensor(2*q-1,dtype=x.dtype),delta=1.)
            synthetic.backward();gradient=float(x.grad)
            assert (gradient==0 if q==.5 else gradient*(q-.5)<0)
            semantic.append({'q':q,'gradient_at_old_margin':gradient})
        save(out/'objective_semantics.json',{'passed':True,'neutral_keeps_old_margin':True,'same_direction_reinforces_at_start':True,'examples':semantic})
        bad=torch.tensor(teacher,device=graph.device);bad[con[0][0]]=bad[con[1][0]]-1
        assert violation(bad,con)>.9
        net=nets[2026];snap=copy.deepcopy(net.state_dict());opt=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5)
        test=next(e for e in examples if (e['active'] & (np.abs(e['q']-.5)>1e-12)).any());initial=float(loss_fn(net,test,types).detach())
        logs=[step(net,opt,test,types,con) for _ in range(8)]
        final=float(loss_fn(net,test,types).detach());changed=float(net()[1].detach().abs().max())
        assert changed>0 and final<initial and all(l['violation']<=1e-10 for l in logs)
        assert torch.count_nonzero(net()[1][~net.gate.bool()])==0
        equivalence_after=equivalence(net,examples,types,panel_loss)
        save(out/'global_loss_gradient_equivalence.json',{'passed':True,'before_updates':equivalence_before,'after_updates':equivalence_after})
        net.load_state_dict(snap);old.assert_frozen(frozen,sources)
        # Exact frozen exported consensus verified without loading evaluation labels.
        expected=old.pd.read_csv(ROOT/'results/v101_20261031_comparison/V10.1_rank_percentile_mean_ranking.csv',usecols=['rank','compact_id']).sort_values('rank')
        np.testing.assert_array_equal(np.lexsort((np.arange(len(teacher)),-teacher)),expected.compact_id.to_numpy())
        save(out/'preflight_checks.json',{'passed':False,'zero_score_exact':True,'zero_full_order_exact':True,
            'neutral_preserves_old_margin':True,'same_direction_no_initial_margin_shrink':True,'labels_loaded':False,
            'protection_rejects_bad_order':True,'nonzero_learning_while_protected':True,
            'test_loss_before':initial,'test_loss_after':final,'test_max_delta':changed,
            'zero_gate_has_zero_delta':True,'frozen_sources_unchanged':True})
        # Check the implicit projection derivative away from active-set transitions.
        projector=net.projector;rng=np.random.default_rng(1061031)
        x=torch.tensor(rng.normal(0,.02,len(teacher)),device=graph.device,dtype=torch.float64,requires_grad=True)
        g=torch.tensor(rng.normal(size=len(teacher)),device=graph.device,dtype=torch.float64)
        z=projector(x);(z*g).sum().backward();checks=[]
        for k in range(3):
            v=torch.tensor(rng.normal(size=len(teacher)),device=graph.device,dtype=torch.float64);v=v/v.norm();eps=1e-6
            with torch.no_grad():numeric=float(((projector(x+eps*v)-projector(x-eps*v))*g).sum()/(2*eps))
            analytic=float((x.grad*v).sum());error=abs(numeric-analytic)
            assert error<2e-4,(numeric,analytic,error)
            checks.append({'numeric':numeric,'analytic':analytic,'error':error})
        joint=projector.audit(z);assert joint['max_group_mean']<1e-10 and joint['max_fixed_delta']==0
        report=json.loads((out/'preflight_checks.json').read_text());report.update({'passed':True,'full_pool_loss_and_gradient_match':True,'reliability_semantics_passed':True,'initial_evidence_preserved':True,'joint_constraints':joint,'finite_difference_checks':checks,'joint_projection_gradient_passed':True})
        save(out/'preflight_checks.json',report);emit(report)
    else:
        for seed,net in nets.items():
            dest=out/f'seed{seed}';dest.mkdir();opt=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5);window=[];logs=[];start=time.perf_counter()
            for cycle in range(30):
                for update in range(20):
                    logs.append({'cycle':cycle+1,'optimizer_step':len(logs)+1,'pair_occurrences':10673,**step(net,opt,None,types,con)})
                with torch.no_grad():s,d=net()
                joint=net.projector.audit(d)
                assert joint['max_group_mean']<=1e-10 and joint['max_fixed_delta']==0
                if cycle>=20:window.append(d.cpu().numpy().copy())
                if cycle%5==4:emit({'seed':seed,'cycle':cycle+1,'loss':logs[-1]['loss'],'accepted':sum(x['accepted'] for x in logs),'seconds':time.perf_counter()-start})
            delta=np.mean(window,axis=0);score=teacher+delta
            assert violation(torch.tensor(score,device=graph.device),con)<=1e-10
            joint=net.projector.audit(delta);assert joint['max_group_mean']<=1e-10
            save(dest/'joint_constraint_audit.json',{**joint,'solver_calls':net.projector.calls,'max_solver_iterations':net.projector.max_iterations})
            np.savez(dest/'final_components.npz',score=score,correction=delta,base=teacher)
            torch.save({'head':net.state_dict(),'config':CONFIG,'seed':seed},dest/'checkpoint.pt')
            old.pd.DataFrame(logs).to_csv(dest/'training_log.csv',index=False)
            frame=graph.data.mapping.copy();frame['ranking_score']=score;frame=frame.sort_values(['ranking_score','compact_id'],ascending=[False,True]);frame['rank']=np.arange(1,len(frame)+1);frame.to_csv(dest/'rna_ranking.csv',index=False)
            save(dest/'summary.json',{'updates':len(logs),'accepted_updates':sum(x['accepted'] for x in logs),
                'mean_step_fraction':np.mean([x['step_fraction'] for x in logs]),'seconds':time.perf_counter()-start,'pair_occurrences':len(logs)*10673,'panels_averaged_each_update':300,
                'max_ordinal_violation':max(x['violation'] for x in logs),'trainable_parameters':sum(p.numel() for p in net.parameters())})
            with torch.no_grad():
                raw=net.head(net.features).squeeze(-1).double();count=net.valid[1:].sum(0)
                raw_delta=net.scale*(.5*raw[0]+.5*(raw[1:]*net.valid[1:]).sum(0)/count.clamp_min(1))*net.gate
                projected_score,projected_delta=net()
            np.savez(dest/'last_checkpoint_projection.npz',raw_delta=raw_delta.cpu().numpy(),projected_delta=projected_delta.cpu().numpy())
            old.assert_frozen(frozen,sources)
    assert before==old.harness.preserved_hashes();save(out/'preservation_checks.json',{'passed':True,'files_unchanged':len(before)})
    save(out/'runtime_and_budget.json',{'mode':args.mode,'preparation_seconds':preparation_seconds,'whole_run_seconds':time.perf_counter()-run_start,'train_pair_occurrences_per_seed':6403800 if args.mode=='train' else 0,'train_pair_occurrences_five_seeds':32019000 if args.mode=='train' else 0,'previous_V107_pair_occurrences_per_seed':21346,'pair_access_ratio':300,'new_simulation_bank_generated':False,'includes_old_pretraining':False})

if __name__=='__main__':main()
