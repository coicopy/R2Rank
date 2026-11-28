"""第6步：准备最多五个可达受控背景。"""
from .runtime import *
from .environment import Simulator

def make_contexts(data,anchor,seed):
    contexts=[{'name':'initial','black':np.zeros(data.nodes,dtype=bool),'path':[]}]
    seen={contexts[0]['black'].tobytes()};calls=0;skipped=[]
    orders=[('original',anchor),('random',np.random.default_rng(seed+43100).permutation(anchor))]
    for label,order in orders:
        env=Simulator(data);path=[]
        for index,node in enumerate(order,1):
            if not env.black[node]:
                group,local=data.memberships[int(node)][0];env.step(group,local);path.append(int(node));calls+=1
            if index in [100,500]:
                name=f'{label}_candidate{index}';key=env.black.tobytes()
                if env.black.all() or key in seen:skipped.append(name)
                else:
                    contexts.append({'name':name,'black':env.black.copy(),'path':path.copy()});seen.add(key)
            if env.black.all():break
    return contexts,{'background_construction_calls':calls,'skipped_contexts':skipped,
        'contexts':[{'name':c['name'],'controlled':int(c['black'].sum()),'path':c['path']} for c in contexts]}

