"""第5步：PPO、类内知识保留、B的类型约束与辅助排序训练。"""
from .runtime import *

def gae_returns(rewards,values,dones,next_value,gamma=.99,lam=.95):
    advantages=np.zeros(len(rewards),dtype=np.float32);last=0.
    for t in range(len(rewards)-1,-1,-1):
        future=next_value if t==len(rewards)-1 else values[t+1]
        mask=1.-float(dones[t])
        delta=rewards[t]+gamma*mask*future-values[t]
        last=delta+gamma*lam*mask*last;advantages[t]=last
    return advantages,advantages+np.asarray(values,dtype=np.float32)


class PPO:
    def __init__(self,network,learning_rate=3e-4,clip=.2,epochs=4,batch_size=8,
                 entropy_coefficient=.01,value_coefficient=.5,target_kl=.03,seed=2026):
        self.net=network;self.rng=np.random.default_rng(seed)
        self.optimizer=torch.optim.Adam(network.parameters(),lr=learning_rate,eps=1e-5)
        self.clip=clip;self.epochs=epochs;self.batch_size=batch_size
        self.entropy_coefficient=entropy_coefficient;self.value_coefficient=value_coefficient
        self.target_kl=target_kl;self.updates=0

    def update(self,rollout,next_value):
        states=np.stack(rollout['states']);n=len(states)
        advantages,returns=gae_returns(rollout['rewards'],rollout['values'],rollout['dones'],next_value)
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        device=self.net.graph.device
        action=torch.as_tensor(rollout['actions'],dtype=torch.long,device=device)
        old_lp=torch.as_tensor(rollout['log_probs'],dtype=torch.float32,device=device)
        advantage=torch.as_tensor(advantages,device=device);ret=torch.as_tensor(returns,device=device)
        logs=[];stopped=False;start=time.perf_counter()
        self.net.train()
        for epoch in range(self.epochs):
            epoch_kl=[]
            for begin in range(0,n,self.batch_size):
                # One fresh permutation per epoch, set just before first minibatch.
                if begin==0:permutation=self.rng.permutation(n)
                indices=permutation[begin:begin+self.batch_size]
                idx=torch.as_tensor(indices,device=device)
                logits,value=self.net(states[indices])
                dist=torch.distributions.Categorical(logits=logits)
                lp=dist.log_prob(action[idx]);logratio=lp-old_lp[idx];ratio=logratio.exp()
                policy=torch.maximum(-advantage[idx]*ratio,
                                     -advantage[idx]*ratio.clamp(1-self.clip,1+self.clip)).mean()
                value_loss=.5*(value-ret[idx]).square().mean()
                entropy=dist.entropy().mean()
                loss=policy+self.value_coefficient*value_loss-self.entropy_coefficient*entropy
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(self.net.parameters(),.5)
                if not torch.isfinite(grad):raise FloatingPointError('Nonfinite PPO gradient')
                self.optimizer.step();self.updates+=1
                kl=float(((ratio-1)-logratio).mean().detach());epoch_kl.append(kl)
                logs.append({'policy_loss':float(policy.detach()),'value_loss':float(value_loss.detach()),
                    'entropy':float(entropy.detach()),'approx_kl':kl,
                    'clip_fraction':float(((ratio-1).abs()>self.clip).float().mean().detach()),
                    'gradient':float(grad)})
            if np.mean(epoch_kl)>self.target_kl:stopped=True;break
        return {**{key:float(np.mean([r[key] for r in logs])) for key in logs[0]},
                'optimizer_updates':self.updates,'epochs_completed':epoch+1,'kl_early_stop':stopped,
                'rollout_states':n,'update_seconds':time.perf_counter()-start}


def blank_rollout():return {k:[] for k in ['states','actions','log_probs','values','rewards','dones']}


def safe_entropy(lp):
    safe=lp.masked_fill(~torch.isfinite(lp),0.)
    return -(lp.exp()*safe).sum(-1)


def hierarchical_terms(net,states,type_lp,conditional,reference):
    """Equal-type normalized entropies and KL(reference within || new within)."""
    black=torch.as_tensor(states,dtype=torch.bool,device=net.graph.device)
    if black.ndim==1:black=black[None]
    active=torch.stack([(~black[:,net.graph.ids[t]]).any(1) for t in TYPES],1)
    count=active.sum(1)
    type_entropy=torch.where(count>1,safe_entropy(type_lp)/count.clamp_min(2).float().log(),0.)
    within_sum=type_entropy.new_zeros(len(black));kl_sum=within_sum.clone()
    for j,t in enumerate(TYPES):
        n=(~black[:,net.graph.ids[t]]).sum(1);lp=conditional[t]
        normalized=torch.where(n>1,safe_entropy(lp)/n.clamp_min(2).float().log(),0.)
        within_sum+=normalized
        if reference is not None:
            ref=reference[:,net.graph.ids[t]]
            ref_safe=ref.masked_fill(~torch.isfinite(ref),0.)
            lp_safe=lp.masked_fill(~torch.isfinite(lp),0.)
            kl=(ref.exp()*(ref_safe-lp_safe)).sum(1).clamp_min(0.)
            kl_sum+=kl
    return type_entropy.mean(),(within_sum/count).mean(),(kl_sum/count).mean()


class ReferenceAPPO:
    def __init__(self,net,teacher,batch_size=16,epochs=4,seed=2026):
        self.net=net;self.teacher=teacher;self.batch_size=batch_size;self.epochs=epochs
        self.rng=np.random.default_rng(seed);self.updates=0;self.stage=None
        self.optimizer=torch.optim.Adam(net.parameters(),lr=3e-4,eps=1e-5)
        self.set_stage('gate_warmup')

    def set_stage(self,stage):
        assert stage in ['gate_warmup','joint'];self.stage=stage
        for name,param in self.net.named_parameters():
            param.requires_grad_(stage=='joint' or name.startswith(('type_head.','critic.')))
        for group in self.optimizer.param_groups:group['lr']=3e-4 if stage=='gate_warmup' else 1e-4

    @torch.no_grad()
    def reference_probabilities(self,states):
        refs=[];g=self.net.graph
        self.teacher.eval()
        for begin in range(0,len(states),self.batch_size):
            _,_,_,conditional=self.teacher.distribution_parts(states[begin:begin+self.batch_size])
            packed=torch.empty((len(next(iter(conditional.values()))),g.data.nodes),device=g.device)
            for t in TYPES:packed[:,g.ids[t]]=conditional[t]
            refs.append(packed)
        return torch.cat(refs)

    def update(self,rollout,next_value):
        states=np.stack(rollout['states']);n=len(states);device=self.net.graph.device
        advantages,returns=gae_returns(rollout['rewards'],rollout['values'],rollout['dones'],next_value)
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        action=torch.as_tensor(rollout['actions'],device=device,dtype=torch.long)
        old_lp=torch.as_tensor(rollout['log_probs'],device=device,dtype=torch.float32)
        advantage=torch.as_tensor(advantages,device=device);ret=torch.as_tensor(returns,device=device)
        start=time.perf_counter();reference=self.reference_probabilities(states)
        logs=[];stopped=False;self.net.train()
        for epoch in range(self.epochs):
            permutation=self.rng.permutation(n);epoch_kl=[]
            for begin in range(0,n,self.batch_size):
                indices=permutation[begin:begin+self.batch_size];idx=torch.as_tensor(indices,device=device)
                logits,value,type_lp,conditional=self.net.distribution_parts(states[indices])
                dist=torch.distributions.Categorical(logits=logits)
                lp=dist.log_prob(action[idx]);logratio=lp-old_lp[idx];ratio=logratio.exp()
                policy=torch.maximum(-advantage[idx]*ratio,-advantage[idx]*ratio.clamp(.8,1.2)).mean()
                value_loss=.5*(value-ret[idx]).square().mean()
                ht,hw,retention=hierarchical_terms(self.net,states[indices],type_lp,conditional,reference[idx])
                loss=policy+.5*value_loss-.05*ht-.01*hw+.05*retention
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite V4.2 loss')
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(self.net.parameters(),.5)
                if not torch.isfinite(grad):raise FloatingPointError('Nonfinite V4.2 gradients')
                self.optimizer.step();self.updates+=1
                kl=float(((ratio-1)-logratio).mean().detach());epoch_kl.append(kl)
                logs.append({'policy_loss':float(policy.detach()),'value_loss':float(value_loss.detach()),
                    'type_entropy_normalized':float(ht.detach()),'within_entropy_normalized':float(hw.detach()),
                    'conditional_reference_KL':float(retention.detach()),'approx_kl':kl,
                    'clip_fraction':float(((ratio-1).abs()>.2).float().mean().detach()),'gradient':float(grad)})
            if np.mean(epoch_kl)>.03:stopped=True;break
        return {**{k:float(np.mean([r[k] for r in logs])) for k in logs[0]},
            'stage':self.stage,'learning_rate':self.optimizer.param_groups[0]['lr'],
            'optimizer_updates':self.updates,'epochs_completed':epoch+1,'kl_early_stop':stopped,
            'rollout_states':n,'update_seconds':time.perf_counter()-start}


def uniform_reference_kl(raw_lp,states,graph):
    black=torch.as_tensor(states,dtype=torch.bool,device=graph.device)
    if black.ndim==1:black=black[None]
    active=torch.stack([(~black[:,graph.ids[t]]).any(1) for t in TYPES],1)
    count=active.sum(1);safe=raw_lp.masked_fill(~active,0.)
    per_state=-(safe.sum(1)/count)-count.float().log()
    eligible=black.float().mean(1)<EARLY_COVERAGE
    return per_state[eligible].mean() if bool(eligible.any()) else safe.sum()*0.


class ReferenceBPPO(ReferenceAPPO):
    def set_stage(self,stage):
        assert stage in ['gate_warmup','joint'];self.stage=stage
        for name,p in self.net.named_parameters():
            p.requires_grad_(stage=='joint' or name.startswith(('type_head.','critic.','ranking_head.')))
        for group in self.optimizer.param_groups:group['lr']=3e-4 if stage=='gate_warmup' else 1e-4

    def update(self,rollout,next_value):
        states=np.stack(rollout['states']);n=len(states);device=self.net.graph.device
        advantages,returns=gae_returns(rollout['rewards'],rollout['values'],rollout['dones'],next_value)
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        actions=torch.as_tensor(rollout['actions'],device=device,dtype=torch.long)
        old=torch.as_tensor(rollout['log_probs'],device=device,dtype=torch.float32)
        advantage=torch.as_tensor(advantages,device=device);ret=torch.as_tensor(returns,device=device)
        start=time.perf_counter();reference=self.reference_probabilities(states);logs=[];stopped=False
        for epoch in range(self.epochs):
            epoch_kl=[]
            for indices in np.array_split(self.rng.permutation(n),int(np.ceil(n/self.batch_size))):
                idx=torch.as_tensor(indices,device=device)
                logits,value,tlp,conditional,raw,_=self.net.details(states[indices])
                dist=torch.distributions.Categorical(logits=logits);lp=dist.log_prob(actions[idx])
                logratio=lp-old[idx];ratio=logratio.exp()
                policy=torch.maximum(-advantage[idx]*ratio,-advantage[idx]*ratio.clamp(.8,1.2)).mean()
                value_loss=.5*(value-ret[idx]).square().mean()
                ht,hw,retention=hierarchical_terms(self.net,states[indices],tlp,conditional,reference[idx])
                barrier=uniform_reference_kl(raw,states[indices],self.net.graph)
                loss=policy+.5*value_loss-.05*ht-.01*hw+.05*retention+EARLY_KL*barrier
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite V43 PPO loss')
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(self.net.parameters(),.5)
                if not torch.isfinite(grad):raise FloatingPointError('Nonfinite V43 gradient')
                self.optimizer.step();self.updates+=1
                kl=float(((ratio-1)-logratio).mean().detach());epoch_kl.append(kl)
                logs.append({'policy_loss':float(policy.detach()),'value_loss':float(value_loss.detach()),
                    'type_entropy_normalized':float(ht.detach()),'within_entropy_normalized':float(hw.detach()),
                    'conditional_reference_KL':float(retention.detach()),'early_uniform_KL':float(barrier.detach()),
                    'approx_kl':kl,'gradient':float(grad),
                    'clip_fraction':float(((ratio-1).abs()>.2).float().mean().detach())})
            if np.mean(epoch_kl)>.03:stopped=True;break
        return {**{k:float(np.mean([r[k] for r in logs])) for k in logs[0]},'stage':self.stage,
            'learning_rate':self.optimizer.param_groups[0]['lr'],'optimizer_updates':self.updates,
            'epochs_completed':epoch+1,'kl_early_stop':stopped,'rollout_states':n,
            'update_seconds':time.perf_counter()-start}

    def rank_update(self,examples):
        logs=[]
        if not examples:return {'rank_optimizer_steps':0,'pair_count':0,'rank_loss':0.}
        states=np.stack([e['black'] for e in examples]);reference=self.reference_probabilities(states)
        pair_count=sum(e['pair_count'] for e in examples)
        for epoch in range(RANK_EPOCHS):
            for j,e in enumerate(examples):
                if not e['pair_count']:continue
                state=e['black'];roots=torch.as_tensor(e['roots'],device=self.net.graph.device)
                gains=torch.as_tensor(e['gains'],device=self.net.graph.device,dtype=torch.float32)
                positive=gains[:,None]>gains[None,:]
                details=self.net.details(state);pred=self.net.rank_from_hidden(details[5],state)[0,roots]
                pair_loss=F.softplus(-(pred[:,None]-pred[None,:])[positive]).mean()
                _,_,retention=hierarchical_terms(self.net,state,details[2],details[3],reference[j:j+1])
                loss=RANK_WEIGHT*pair_loss+.05*retention
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                grad=nn.utils.clip_grad_norm_(self.net.parameters(),.5)
                if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('Bad rank update')
                self.optimizer.step();self.updates+=1
                logs.append(float(pair_loss.detach()))
        return {'rank_optimizer_steps':len(logs),'pair_count':pair_count,
            'rank_loss':float(np.mean(logs)) if logs else 0.,'optimizer_updates':self.updates}

