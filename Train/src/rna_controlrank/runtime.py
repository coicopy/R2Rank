"""运行路径、随机状态与共同参数。所有输入均位于本项目内。"""
from pathlib import Path
import sys, json, hashlib, random, time, os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'third_party'))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
DATA=ROOT/'data'
MODELS=Path(os.environ.get('RNA_MODELS_DIR',ROOT/'models')).resolve()
TYPES=['lncrna','mirna','mrna']
FEATURES=['controlled_sign','log_lnc_degree','log_mi_degree','log_m_degree','core_fraction',
          'log_white_lnc_degree','log_white_mi_degree','log_white_m_degree',
          'controlled_neighbor_fraction','controlled_with_one_white_neighbor','global_controlled_fraction']
EPSILON=.15
EARLY_KL=.05
EARLY_COVERAGE=.10
RANK_WEIGHT=.05
RESIDUAL_BOUND=.5
RANK_EPOCHS=4
WINDOW=10
GLOBAL_BOUND=.5
DISCOVERY_LR=2e-4
SEARCH_LOSS=.05
BAND_KL=.1
PREFIX_MARGIN=.05
RAW_L2=.001
DISCOVERY_EPOCHS=4
def model_dir(seed,role):return MODELS/'pretrained'/f'seed{seed}'/role
def source_hashes():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def emit(value):print(json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)


def rng_state(ppo):
    n=np.random.get_state()
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'python':random.getstate(),'numpy':[n[0],n[1].tolist(),n[2],n[3],n[4]],
            'ppo_numpy':ppo.rng.bit_generator.state}


def restore_rng(state,ppo):
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    ppo.rng.bit_generator.state=state['ppo_numpy']


@torch.no_grad()
def initial_probabilities(net):
    net.eval();logits,value=net(np.zeros(net.graph.data.nodes,dtype=bool))
    prob=torch.softmax(logits,1)[0].cpu().numpy()
    assert np.isfinite(prob).all() and abs(float(prob.sum())-1)<1e-5
    return prob,float(value[0])


def checkpoint(ppo,env,progress,path,config):
    torch.save({'model':ppo.net.state_dict(),'optimizer':ppo.optimizer.state_dict(),
        'rng':rng_state(ppo),'environment_black':torch.as_tensor(env.black.copy()),
        'progress':progress,'asset_sha256':ppo.net.graph.data.asset_sha256,
        'optimizer_updates':ppo.updates,'training_config':config,
        'rollout_buffer_empty_at_checkpoint':True},path)

