"""预训练轨迹调度：完整回合和8组64步短轨迹。"""
from .runtime import *

def new_cursor():
    return {'phase':'full','cycle':1,'short_index':0,'trajectory_id':1,'trajectory_actions':0,
            'steps':0,'full_steps':0,'short_steps':0,'full_episodes':[],'short_trajectories':[],
            'initial_state_visits':0,'rollouts':0}


def advance_trajectory(cursor,env,done,short_count,cycles):
    kind=cursor['phase'];record={'cycle':cursor['cycle'],'trajectory_id':cursor['trajectory_id'],
        'actions':cursor['trajectory_actions'],'end_step':cursor['steps'],
        'controlled':int(env.black.sum()),'terminated':bool(done),'truncated':not bool(done)}
    cycle_finished=False
    if kind=='full':
        assert done
        record['episode']=len(cursor['full_episodes'])+1
        cursor['full_episodes'].append(record);cursor['phase']='short';cursor['short_index']=1
    else:
        record['short_index']=cursor['short_index'];cursor['short_trajectories'].append(record)
        if cursor['short_index']<short_count:cursor['short_index']+=1
        else:
            cycle_finished=True
            if cursor['cycle']==cycles:cursor['phase']='finished'
            else:cursor['cycle']+=1;cursor['phase']='full';cursor['short_index']=0
    if cursor['phase']!='finished':
        env.reset();cursor['trajectory_actions']=0;cursor['trajectory_id']+=1
    return record,cycle_finished

