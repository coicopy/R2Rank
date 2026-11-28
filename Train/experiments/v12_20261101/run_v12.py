from pathlib import Path
import sys,json,time,copy,argparse
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'experiments/v108_20261031'))
import run_v108 as p
from full_pool import pack_pool

def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def bernkl(q,logits):
    return torch.nn.functional.softplus(logits)-q*logits+q*torch.log(q)+(1-q)*torch.log1p(-q)

def build_targets(graph,records,out):
    contexts,_=p.old.make_shared_contexts(graph.data);adj=graph.data.adjacency;types=graph.data.true_types;n=len(types)
    rng=np.random.default_rng(1201101);fold=np.empty(n,int);fold[rng.permutation(n)]=np.arange(n)%5
    rows=[];features=[];targets=[]
    for rec in records:
        for c in rec['contexts']:
            k=c['context_index'];black=contexts[k]['black'];white=adj@((~black)[:,None]*np.eye(3)[types])
            for row in c['results']:
                node=row['root'];assert not black[node]
                continuous=np.r_[np.log1p(adj[node].sum()),np.log1p(white[node]),black.mean()]
                onehot=np.eye(3)[types[node]];x=np.r_[continuous,continuous**2,onehot,np.outer(onehot,continuous).ravel()]
                for plan,case in enumerate(row['cases']):
                    rows.append((rec['cycle'],k,node,plan,fold[node]));features.append(x);targets.append(np.arcsinh(case['delta']))
    X=np.array(features);Y=np.array(targets);rows=np.array(rows);pred=np.empty(len(Y));z=np.empty(len(Y));audit=[]
    for f in range(5):
        test=rows[:,4]==f;train=~test;assert not set(rows[train,2])&set(rows[test,2])
        scaler=StandardScaler().fit(X[train]);model=Ridge(alpha=1.).fit(scaler.transform(X[train]),Y[train])
        sigma=max(float(np.std(Y[train]-model.predict(scaler.transform(X[train])))),1e-6)
        pred[test]=model.predict(scaler.transform(X[test]));z[test]=(Y[test]-pred[test])/sigma
        audit.append({'fold':f,'train_nodes':len(set(rows[train,2])),'test_nodes':len(set(rows[test,2])),'node_overlap':0,
            'test_mse':float(np.mean((Y[test]-pred[test])**2)),'train_mean_test_mse':float(np.mean((Y[test]-Y[train].mean())**2)),'train_residual_scale':sigma})
        np.savez(out/f'baseline_fold{f}.npz',feature_mean=scaler.mean_,feature_scale=scaler.scale_,coef=model.coef_,intercept=model.intercept_,residual_scale=sigma)
    pd.DataFrame({'node':np.arange(n),'fold':fold}).to_csv(out/'node_folds.csv',index=False)
    frame=pd.DataFrame(rows,columns=['panel','context','node','plan','fold']);frame['asinh_gain']=Y;frame['prediction']=pred;frame['advantage']=z;frame.to_csv(out/'crossfit_predictions.csv',index=False)
    lookup={tuple(key):value for key,value in zip(rows[:,:4],z)}
    pool=pd.read_csv(R/'results/v108_20261031_five_seeds/full_pool.csv');evidence=[]
    for row in pool.itertuples():
        available=[];values=[]
        for k in range(5):
            if (row.panel,k,row.first,0) in lookup and (row.panel,k,row.second,0) in lookup:
                dif=[lookup[(row.panel,k,row.first,t)]-lookup[(row.panel,k,row.second,t)] for t in range(3)]
                available.append(k);values.append(float(np.tanh(dif).mean()))
        assert available[0]==0 and len(available)>=2
        target,reliability=p.robust_target(values[0],values[1:])
        evidence.append({'panel':row.panel,'first':row.first,'second':row.second,'target':target,'common_contexts':len(available),'reliability':reliability})
    result=pd.DataFrame(evidence);result['coefficient']=pool.coefficient.to_numpy();result.to_csv(out/'full_pool.csv',index=False)
    nonzero=result[abs(result.target)>1e-12];nodes=set(nonzero['first'])|set(nonzero['second'])
    report={'folds':audit,'records':len(Y),'nodes_with_nonzero_evidence':len(nodes),'nonzero_pairs':len(nonzero),
        'type_coverage':[sum(types[list(nodes)]==k).item() for k in range(3)],'shared_pairs':len(result),'minimum_common_contexts':int(result.common_contexts.min()),
        'all_predictions_exclude_own_RNA':True,'labels_used':False,'new_validation_states_used':False}
    assert len(nodes)>=.8*2831 and len(nonzero)>0
    write(out/'crossfit_coverage.json',report);print(json.dumps(report),flush=True);return result

class Ranker(p.Ranker):
    def configure_trust(self,a,b,epsilon):
        self.pa=a;self.pb=b;self.epsilon=epsilon;self.q0=torch.sigmoid((self.base[a]-self.base[b])/self.scale)
    def prior(self,delta):return bernkl(self.q0,(self.base[self.pa]-self.base[self.pb]+delta[self.pa]-delta[self.pb])/self.scale).mean()
    def trust(self,delta):
        with torch.no_grad():
            raw=float(self.prior(delta));lo=0.;hi=1.
            if raw<=self.epsilon:return delta
            for _ in range(45):
                mid=(lo+hi)/2
                if float(self.prior(delta*mid))<=self.epsilon:lo=mid
                else:hi=mid
            alpha=lo
            m=(self.base[self.pa]-self.base[self.pb]+alpha*(delta[self.pa]-delta[self.pb]))/self.scale
            denominator=((torch.sigmoid(m)-self.q0)*(delta[self.pa]-delta[self.pb])/self.scale).mean()
        kl=self.prior(alpha*delta)
        differentiable_alpha=alpha-(kl-kl.detach())/denominator.clamp_min(1e-14)
        return differentiable_alpha*delta
    def forward(self):
        _,delta=super().forward();delta=self.trust(delta);return self.base+delta,delta

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['check','train'],required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    out=args.out;out.mkdir(exist_ok=False);torch.set_num_threads(4);start=time.perf_counter();before=p.old.harness.preserved_hashes()
    if args.mode=='train':assert json.loads((R/'results/v12_20261101_preflight/preflight_checks.json').read_text())['passed']
    graph=p.old.FullGraph(p.old.Data('cuda:0'));legacy,records,bank,frozen,scores,orders,sources=p.old.prepare(graph,out,R/'results/v104_20261031_preflight_verified/shared_bank')
    pool=build_targets(graph,records,out);teacher,_=p.old.fuse(list(scores.values()));con0=np.load(R/'results/v108_20261031_five_seeds/ordinal_constraints.npz')
    np.testing.assert_array_equal(teacher,con0['base']);gate=con0['gate'];con=tuple(torch.tensor(con0[k],device=graph.device) for k in ['winner','loser','lower'])
    p.GROUP_LABELS=np.array(json.loads((R/'results/v108_20261031_five_seeds/evidence_components.json').read_text())['labels'])
    # Entire graph participates in fixed cyclic pairs under a random permutation, independent of ranks/labels.
    perm=np.random.default_rng(1202101).permutation(len(teacher));a=np.tile(perm,4);b=np.concatenate([np.roll(perm,k) for k in [1,7,31,127]])
    np.savez(out/'prior_pairs.npz',first=a,second=b);a=torch.tensor(a,device=graph.device);b=torch.tensor(b,device=graph.device)
    base=torch.tensor(teacher,device=graph.device);scale=float(teacher.std());q=torch.sigmoid((base[a]-base[b])/scale);disagreement=[]
    for s in scores.values():
        percentile,_=p.old.fuse([s]);v=torch.tensor(percentile,device=graph.device)
        disagreement.append(float(bernkl(q,(v[a]-v[b])/scale).mean()))
    leave_out=[]
    for s in scores.values():
        percentile,_=p.old.fuse([s]);consensus_without=(5*teacher-percentile)/4;v=torch.tensor(consensus_without,device=graph.device)
        leave_out.append(float(bernkl(q,(v[a]-v[b])/scale).mean()))
    epsilon=float(np.median(leave_out));uninformative=float(bernkl(q,torch.zeros_like(q)).mean())
    assert 0<epsilon<uninformative
    protocol={'version':'V12','baseline':'5-fold RNA-grouped ridge alpha=1 on standardized structural features; signed asinh gain preserves negative marginal contributions',
      'epsilon':epsilon,'old_model_prior_disagreement':disagreement,'leave_one_out_consensus_KL':leave_out,'epsilon_source':'median leave-one-old-model-out consensus KL','uninformative_KL':uninformative,'prior_pairs':len(a),
      'prior_implementation':'hard convex radial trust layer after original joint projection; implicit derivative',
      'evidence_loss':'panel/type-weighted Bernoulli KL with target sigmoid(old_margin + robust conditional advantage)',
      'cycles':30,'updates':600,'last_window':10,'lr':3e-4,'extra_data':False,'labels_in_training':False,'new_PPO_updates':0,
      'retained_original_pairs_and_gate':True,'features':'original frozen 47D; V11 new encoder not used'}
    write(out/'protocol.json',protocol);np.savez(out/'ordinal_constraints.npz',**{k:con0[k] for k in con0.files})
    write(out/'evidence_components.json',{'labels':p.GROUP_LABELS.tolist()})
    i=torch.tensor(pool['first'].to_numpy(),device=graph.device);j=torch.tensor(pool['second'].to_numpy(),device=graph.device)
    w=torch.tensor(pool.coefficient.to_numpy(),device=graph.device);e=torch.tensor(pool.target.to_numpy(),device=graph.device)
    qstar=torch.sigmoid((base[i]-base[j])/scale+e)
    def loss(net):
        score,d=net();return (w*bernkl(qstar,(score[i]-score[j])/scale)).sum()
    def step(net,opt):
        value=loss(net);opt.zero_grad();value.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        with torch.no_grad():score,d=net();prior=float(net.prior(d));joint=net.projector.audit(d)
        assert prior<=epsilon+1e-10 and joint['max_group_mean']<1e-10 and joint['max_ordinal_violation']<1e-10
        return {'loss':float(value.detach()),'prior_KL':prior,'max_ordinal_violation':joint['max_ordinal_violation'],'pair_occurrences':len(i),'prior_pair_occurrences':len(a)}
    nets={}
    for seed in p.SEEDS:
        net=Ranker(legacy[seed],teacher,gate);net.configure_projection(con);net.configure_trust(a,b,epsilon);nets[seed]=net
        np.testing.assert_array_equal(net()[0].detach().cpu(),teacher)
    if args.mode=='check':
        net=nets[2026];opt=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5);initial=float(loss(net).detach());logs=[step(net,opt) for _ in range(12)];final=float(loss(net).detach());delta=net()[1].detach()
        assert final<initial and float(delta.abs().max())>1e-6
        # Verify both an active trust bound and its implicit gradient.
        gen=torch.Generator(device=graph.device);gen.manual_seed(1211031)
        x=torch.randn(len(teacher),device=graph.device,dtype=torch.float64,generator=gen,requires_grad=True)
        z=net.trust(x);assert abs(float(net.prior(z).detach())-epsilon)<1e-9
        g=torch.randn(len(teacher),device=graph.device,dtype=torch.float64,generator=gen);(g*z).sum().backward()
        direction=torch.randn(len(teacher),device=graph.device,dtype=torch.float64,generator=gen);direction/=direction.norm()
        with torch.no_grad():numeric=float(((net.trust(x+1e-5*direction)-net.trust(x-1e-5*direction))*g).sum()/2e-5)
        analytic=float((x.grad*direction).sum());assert abs(numeric-analytic)<1e-5
        zero=torch.zeros_like(base,requires_grad=True);anchor=bernkl(q,(base[a]-base[b]+zero[a]-zero[b])/scale).mean();gradient=torch.autograd.grad(anchor,zero)[0];assert float(gradient.abs().max())<1e-12
        p.old.assert_frozen(frozen,sources)
        write(out/'preflight_checks.json',{'passed':True,'zero_exact':True,'no_self_node_in_baseline_fit':True,'loss_before':initial,'loss_after':final,'max_delta':float(delta.abs().max()),'epsilon':epsilon,'uninformative_KL':uninformative,'active_trust_numeric_gradient':numeric,'active_trust_analytic_gradient':analytic,'zero_evidence_prior_gradient_zero':True,'labels_loaded':False})
    else:
        for seed,net in nets.items():
            dest=out/f'seed{seed}';dest.mkdir();opt=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5);window=[];logs=[];st=time.perf_counter()
            for cycle in range(30):
                for _ in range(20):logs.append({'optimizer_step':len(logs)+1,**step(net,opt)})
                if cycle>=20:window.append(net()[1].detach().cpu().numpy())
                if cycle%10==9:print(json.dumps({'seed':seed,'cycle':cycle+1,**logs[-1]}),flush=True)
            delta=np.mean(window,axis=0);score=teacher+delta;assert float(net.prior(torch.tensor(delta,device=graph.device)))<=epsilon+1e-10
            np.savez(dest/'final_components.npz',score=score,correction=delta,base=teacher)
            torch.save({'head':net.state_dict(),'seed':seed,'config':protocol},dest/'checkpoint.pt');pd.DataFrame(logs).to_csv(dest/'training_log.csv',index=False)
            frame=graph.data.mapping.copy();frame['ranking_score']=score;frame=frame.sort_values(['ranking_score','compact_id'],ascending=[False,True]);frame['rank']=np.arange(1,len(frame)+1);frame.to_csv(dest/'rna_ranking.csv',index=False)
            write(dest/'summary.json',{'steps':600,'seconds':time.perf_counter()-st,'pair_occurrences':600*len(i),'prior_pair_occurrences':600*len(a),'joint':net.projector.audit(delta),'prior_KL':float(net.prior(torch.tensor(delta,device=graph.device)))})
            p.old.assert_frozen(frozen,sources)
    assert before==p.old.harness.preserved_hashes();write(out/'preservation_checks.json',{'passed':True,'files_unchanged':len(before)})
    write(out/'runtime.json',{'seconds':time.perf_counter()-start,'old_pretraining_included':False,'new_simulation_calls':0,'mode':args.mode})
if __name__=='__main__':main()
