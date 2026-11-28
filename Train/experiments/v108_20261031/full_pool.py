"""Vectorized exact mean of the original 300 panel objectives."""
from types import SimpleNamespace
import numpy as np
import torch

def pack_pool(examples,types,device):
    i=[];j=[];target=[];weight=[];panel=[]
    kinds=types.detach().cpu().numpy()
    for p,e in enumerate(examples):
        roots=np.array(e['roots']);t=kinds[roots];active=e['active']
        groups=[(a,b,active&(t[:,None]==a)&(t[None,:]==b)) for a in range(3) for b in range(3)]
        groups=[(a,b,m) for a,b,m in groups if m.any()];same=sum(a==b for a,b,m in groups);cross=len(groups)-same
        for a,b,m in groups:
            x,y=np.where(m);coefficient=(1/same if a==b else .5/cross)/len(x)/len(examples)
            i.extend(roots[x]);j.extend(roots[y]);target.extend(2*e['q'][x,y]-1);weight.extend([coefficient]*len(x));panel.extend([p+1]*len(x))
    return {'first':torch.tensor(i,device=device),'second':torch.tensor(j,device=device),
            'target':torch.tensor(target,device=device,dtype=torch.float64),
            'weight':torch.tensor(weight,device=device,dtype=torch.float64),'panel':panel}

def value(delta,scale,pool):
    change=(delta[pool['first']]-delta[pool['second']])/scale
    losses=torch.nn.functional.huber_loss(change,pool['target'],reduction='none',delta=1.)
    return (pool['weight']*losses).sum()+.001*(delta/scale).square().mean()

def equivalence(net,examples,types,panel_loss):
    records=[]
    # Nonzero unconstrained output tests all grouping and L2 terms in float64.
    generator=torch.Generator(device=net.device);generator.manual_seed(1081031)
    sample=(torch.randn(len(net.base),device=net.device,dtype=torch.float64,generator=generator)*net.scale*.1).requires_grad_()
    proxy=SimpleNamespace(device=net.device,scale=net.scale)
    class Fixed:
        device=net.device;scale=net.scale
        def __call__(self):return net.base+sample,sample
    reference=torch.stack([panel_loss(Fixed(),e,types) for e in examples]).mean()
    vector=value(sample,net.scale,net.pool)
    rg=torch.autograd.grad(reference,sample,retain_graph=True)[0];vg=torch.autograd.grad(vector,sample)[0]
    difference=abs(float(reference.detach()-vector.detach()));gd=float((rg-vg).abs().max())
    assert difference<1e-12 and gd<1e-12,(difference,gd)
    records.append({'space':'float64 output delta','loss_difference':difference,'gradient_max_difference':gd})
    # Same constrained forward, two independent objective implementations.
    _,delta=net();parameters=list(net.parameters())
    class Shared:
        device=net.device;scale=net.scale
        def __call__(self):return net.base+delta,delta
    reference=torch.stack([panel_loss(Shared(),e,types) for e in examples]).mean()
    vector=value(delta,net.scale,net.pool)
    rg=torch.autograd.grad(reference,parameters,retain_graph=True);vg=torch.autograd.grad(vector,parameters)
    gd=max(float((a-b).abs().max()) for a,b in zip(rg,vg));difference=abs(float((reference-vector).detach()))
    assert difference<1e-12 and gd<1e-6,(difference,gd)
    records.append({'space':'float32 trainable parameters through joint layer','loss_difference':difference,'gradient_max_difference':gd})
    return records
