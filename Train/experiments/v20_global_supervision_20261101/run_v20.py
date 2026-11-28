"""Frozen V12 evidence, learned masked background pooling. No evaluation labels."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import torch
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'experiments/v12_20261101'))
import run_v12 as previous
p = previous.p

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

class TypeAttentionRanker(previous.Ranker):
    def __init__(self, legacy, teacher, gate):
        super().__init__(legacy, teacher, gate)
        self.trunk = self.head[:2]
        self.type_heads = torch.nn.ModuleList([torch.nn.Linear(64,1).to(self.device) for _ in range(3)])
        for head in self.type_heads:
            torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
        del self.head
        self.register_buffer('rna_types', torch.tensor(legacy.graph.data.true_types,device=self.device))
        self.attention = torch.nn.Sequential(torch.nn.Linear(47, 32), torch.nn.Tanh(),
                                             torch.nn.Linear(32, 1)).to(self.device)
        torch.nn.init.zeros_(self.attention[-1].weight)
        torch.nn.init.zeros_(self.attention[-1].bias)

    def weights(self):
        logits = self.attention(self.features[1:]).squeeze(-1).double()
        mask = self.valid[1:].bool()
        # All-invalid columns must stay finite and have exactly zero weights.
        masked = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(masked, dim=0) * mask
        return weights / weights.sum(0).clamp_min(1e-15)

    def forward(self):
        hidden = self.trunk(self.features)
        all_type_values = torch.cat([head(hidden) for head in self.type_heads],dim=-1)
        kind = self.rna_types[None,:,None].expand(hidden.shape[0],-1,1)
        raw = all_type_values.gather(-1,kind).squeeze(-1).double()
        later = (self.weights() * raw[1:]).sum(0)
        delta = self.scale * (.5 * raw[0] + .5 * later) * self.gate
        projected = self.project(self.base + delta) - self.projected_base
        projected = self.trust(projected)
        return self.base + projected, projected

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check', 'train'], required=True)
    args = parser.parse_args()
    out = R/('results/v20_20261101_preflight' if args.mode == 'check' else 'results/v20_20261101_five_seeds')
    out.mkdir(exist_ok=False)
    if args.mode == 'train':
        assert json.loads((R/'results/v20_20261101_preflight/preflight_checks.json').read_text())['passed']
    torch.set_num_threads(4)
    start = time.perf_counter()
    before = p.old.harness.preserved_hashes()
    source = R/'results/v12_20261101_five_seeds'
    protected = {}
    for folder in ['v12_20261101_five_seeds', 'v12_20261101_comparison',
                   'v101_20261031_five_seeds', 'v131_20261101_five_seeds', 'v14_20261101_five_seeds', 'v14_20261101_comparison','v15_20261101_five_seeds','v19_20261101_ten_seeds']:
        for file in (R/'results'/folder).rglob('*'):
            if file.is_file(): protected[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    write(out/'preserved_hashes.json', protected)
    graph = p.old.FullGraph(p.old.Data('cuda:0'))
    legacy, records, bank, frozen, scores, orders, sources = p.old.prepare(
        graph, out, R/'results/v104_20261031_preflight_verified/shared_bank')
    # Reuse exactly the already computed V12 targets, not another baseline fit.
    new_bank=R/'results/v20_global_supervision_20261101_bank'
    assert json.loads((new_bank/'checks.json').read_text())['passed']
    pool = pd.read_csv(new_bank/'full_pool.csv')
    pool.to_csv(out/'full_pool.csv', index=False)
    teacher, _ = p.old.fuse(list(scores.values()))
    con0 = np.load(source/'ordinal_constraints.npz')
    np.testing.assert_array_equal(teacher, con0['base'])
    gate = con0['gate']
    con = tuple(torch.tensor(con0[k], device=graph.device) for k in ['winner','loser','lower'])
    p.GROUP_LABELS = np.array(json.loads((source/'evidence_components.json').read_text())['labels'])
    np.savez(out/'ordinal_constraints.npz', **{k: con0[k] for k in con0.files})
    pairs = np.load(source/'prior_pairs.npz')
    a = torch.tensor(pairs['first'], device=graph.device)
    b = torch.tensor(pairs['second'], device=graph.device)
    old_protocol = json.loads((source/'protocol.json').read_text())
    epsilon = old_protocol['epsilon']
    protocol = {**old_protocol, 'version':'V20-global-supervision',
        'changed_module':'replace local-scope simulation targets by global-closure targets; V15 architecture and scoring feature contexts unchanged',
        'value_head':'shared 47->64 GELU trunk + three 64->1 RNA type outputs; no type quotas',
        'attention_head':'47 -> 32 Tanh -> 1; final layer zero initialization',
        'target_source':'global closure bank with reachable supplemental common states', 'target_sha256':hashlib.sha256((new_bank/'full_pool.csv').read_bytes()).hexdigest(),
        'attention_temperature':1., 'initial_state_weight':.5, 'later_total_weight':.5,
        'new_simulations':'counted separately in bank/checks.json; this training reuses bank', 'new_PPO_updates':0, 'labels_in_training':False,
        'selection':'fixed 600 steps and last ten cycle mean; no checkpoint selection by evaluation',
        'fusion':'V10.1 shared base + equal mean of five residuals',
        'seed_scope':'incremental ranker only; shared frozen pretraining',
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(out/'protocol.json', protocol)
    base = torch.tensor(teacher, device=graph.device)
    scale = float(teacher.std())
    i = torch.tensor(pool['first'].to_numpy(), device=graph.device)
    j = torch.tensor(pool['second'].to_numpy(), device=graph.device)
    w = torch.tensor(pool.coefficient.to_numpy(), device=graph.device)
    e = torch.tensor(pool.target.to_numpy(), device=graph.device)
    qstar = torch.sigmoid((base[i]-base[j])/scale + e)
    def loss(net):
        score, delta = net()
        return (w*previous.bernkl(qstar, (score[i]-score[j])/scale)).sum()
    def step(net, opt):
        value = loss(net); opt.zero_grad(); value.backward()
        attention_grad = float(sum((x.grad.square().sum() for x in net.attention.parameters() if x.grad is not None)).sqrt())
        expert_gradients = [float(head.weight.grad.norm()) for head in net.type_heads]
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        with torch.no_grad():
            score, delta = net(); prior = float(net.prior(delta)); joint = net.projector.audit(delta)
        assert prior <= epsilon+1e-10 and joint['max_group_mean'] < 1e-10 and joint['max_ordinal_violation'] < 1e-10
        return {'loss':float(value.detach()), 'attention_gradient_norm':attention_grad,
                'lncRNA_head_gradient':expert_gradients[0],'miRNA_head_gradient':expert_gradients[1],'mRNA_head_gradient':expert_gradients[2],
                'prior_KL':prior,'max_ordinal_violation':joint['max_ordinal_violation'],
                'pair_occurrences':len(i),'prior_pair_occurrences':len(a)}
    nets = {}
    for seed in p.SEEDS:
        net = TypeAttentionRanker(legacy[seed], teacher, gate)
        net.configure_projection(con); net.configure_trust(a,b,epsilon); nets[seed] = net
        np.testing.assert_array_equal(net()[0].detach().cpu(), teacher)
        weights = net.weights().detach()
        uniform = net.valid[1:].double()/net.valid[1:].sum(0).clamp_min(1)
        torch.testing.assert_close(weights, uniform, rtol=0, atol=1e-15)
    if args.mode == 'check':
        net = nets[2026]
        # The changed pooling initially equals the old pooling even with nonzero values.
        test_values = torch.linspace(-2,3,net.valid.numel(),device=graph.device).reshape(net.valid.shape).double()
        weighted = (net.weights()*test_values[1:]).sum(0)
        mean = (test_values[1:]*net.valid[1:]).sum(0)/net.valid[1:].sum(0).clamp_min(1)
        torch.testing.assert_close(weighted, mean, rtol=0, atol=1e-12)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
        initial = float(loss(net).detach())
        logs = [step(net,opt) for _ in range(60)]
        final = float(loss(net).detach()); weights = net.weights().detach()
        uniform = net.valid[1:].double()/net.valid[1:].sum(0).clamp_min(1)
        attention_change = float((weights-uniform).abs().max())
        assert final < initial and attention_change > 1e-5
        assert max(x['attention_gradient_norm'] for x in logs)>1e-8
        assert float(weights[~net.valid[1:].bool()].abs().sum()) == 0
        torch.testing.assert_close(weights.sum(0), net.valid[1:].any(0).double(), rtol=0,atol=1e-12)
        expert_max = {key:max(row[key] for row in logs) for key in ['lncRNA_head_gradient','miRNA_head_gradient','mRNA_head_gradient']}
        assert all(value>1e-8 for value in expert_max.values())
        report = {**expert_max,'passed':True,'zero_output_recovers_V101':True,'uniform_recovers_original_pooling':True,
                  'invalid_background_weight_zero':True,'loss_before':initial,'loss_after':final,
                  'max_attention_change':attention_change,'max_attention_gradient':max(x['attention_gradient_norm'] for x in logs),
                  'trainable_parameters':sum(x.numel() for x in net.parameters()),'labels_loaded':False}
        write(out/'preflight_checks.json',report); print(json.dumps(report),flush=True)
    else:
        for seed, net in nets.items():
            dest=out/f'seed{seed}'; dest.mkdir(); st=time.perf_counter()
            opt=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5)
            logs=[]; window=[]; attention_window=[]
            initial=float(loss(net).detach())
            for cycle in range(30):
                for _ in range(20):logs.append({'optimizer_step':len(logs)+1,**step(net,opt)})
                if cycle>=20:
                    window.append(net()[1].detach().cpu().numpy())
                    attention_window.append(net.weights().detach().cpu().numpy())
                if cycle%10==9:print(json.dumps({'seed':seed,'cycle':cycle+1,**logs[-1]}),flush=True)
            delta=np.mean(window,axis=0); score=teacher+delta
            assert float(net.prior(torch.tensor(delta,device=graph.device))) <= epsilon+1e-10
            att=np.mean(attention_window,axis=0)
            np.savez(dest/'final_components.npz',score=score,correction=delta,base=teacher,
                     attention_weights=att,valid=net.valid.detach().cpu().numpy())
            torch.save({'head':net.state_dict(),'seed':seed,'config':protocol},dest/'checkpoint.pt')
            pd.DataFrame(logs).to_csv(dest/'training_log.csv',index=False)
            frame=graph.data.mapping.copy(); frame['ranking_score']=score
            frame=frame.sort_values(['ranking_score','compact_id'],ascending=[False,True]);frame['rank']=np.arange(1,len(frame)+1)
            frame.to_csv(dest/'rna_ranking.csv',index=False)
            write(dest/'summary.json',{'steps':600,'seconds':time.perf_counter()-st,
                'initial_loss':initial,'final_loss':float(loss(net).detach()),
                'trainable_parameters':sum(x.numel() for x in net.parameters()),
                'attention_nonzero_gradient_steps':sum(x['attention_gradient_norm']>1e-8 for x in logs),
                'pair_occurrences':600*len(i),'prior_pair_occurrences':600*len(a),
                'joint':net.projector.audit(delta),'prior_KL':float(net.prior(torch.tensor(delta,device=graph.device)))})
            p.old.assert_frozen(frozen,sources)
    p.old.assert_frozen(frozen,sources)
    assert before==p.old.harness.preserved_hashes()
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in protected.items())
    write(out/'preservation_checks.json',{'passed':True,'core_files_unchanged':len(before),'experiment_files_unchanged':len(protected)})
    write(out/'runtime.json',{'seconds':time.perf_counter()-start,'mode':args.mode,'new_simulation_calls':0,
                             'old_pretraining_included':False,'new_PPO_updates':0})

if __name__=='__main__':main()
