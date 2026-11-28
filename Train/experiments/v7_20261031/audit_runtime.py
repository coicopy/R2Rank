"""Read-only historical runtime/device audit; no model optimization."""
from pathlib import Path
import json,hashlib,subprocess
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/runtime_audit_20261031';OUT.mkdir(exist_ok=False)
historic=Path('C:/Users/Administrator/.codex/.chatgpt-projects/g-p-6ac9a39bac3081918c1d454386b3ab8e/HATZFS/reproduction/joint_framework/outputs')
roles={
 '共享HGT PPO基础':'v4_hgt_ppo10_20261026_seed2026',
 '类型策略预热':'v41_type_ppo30_20261027_seed2026',
 '参考A':'v42_independent_gate_20261027_seed2026',
 '参考B':'v43_safe_rank_search_20261027_seed2026'}
history=[]
for label,folder in roles.items():
 p=historic/folder/'training_summary.json';summary=json.loads(p.read_text(encoding='utf-8-sig'))
 history.append({'stage':label,'seed':2026,'steps':summary.get('steps'),'seconds':summary.get('seconds'),
  'peak_GPU_allocated_GiB':summary.get('peak_GPU_allocated_GiB'),'source':str(p),
  'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
ranking=[]
for version in ['v7','v8']:
 p=ROOT/f'results/{version}_20261031_three_seeds/seed2026/training_summary.json'
 ranking.append({'stage':version.upper()+' R排序训练','seed':2026,**json.loads(p.read_text())})
with np.load(ROOT/'data/network.npz') as a:
 nodes=int(a['adjacency'].shape[0]);edges=int(np.count_nonzero(a['adjacency'])//2)
prop=torch.cuda.get_device_properties(0)
result={'device':{'name':torch.cuda.get_device_name(0),'total_GiB':prop.total_memory/1024**3,
 'torch_version':torch.__version__,'cuda_available':torch.cuda.is_available()},
 'python_executable':'C:/Users/Administrator/anaconda3/envs/HATZFS/python.exe',
 'graph':{'nodes':nodes,'undirected_edges':edges,'directed_message_edges':2*edges,'hidden_width':32,'HGT_layers':2,'heads':2},
 'historical_pretraining_seed2026':history,'recent_sorter_training_seed2026':ranking,
 'recent_ranker_trainable_parameters':15873,'recent_R_PPO_updates':0,
 'meaning':'frozen HGT/PPO references and cached features; CPU zero-forcing simulation; CUDA trains R encoder/gates/head',
 'timing_scope':'ranking seconds exclude loading references, graph preparation, spectral decomposition, evaluation and plotting',
 'memory_scope':'PyTorch peak allocated tensors, not total process/device usage or reserved memory',
 'sum_historical_stage_seconds':sum(x['seconds'] for x in history)}
try:result['nvidia_smi_snapshot']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
except Exception as e:result['nvidia_smi_snapshot_error']=str(e)
(OUT/'runtime_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 运行设备与训练时间核查','',
 '设备为本机NVIDIA GeForce RTX 5070 Ti，约16GB显存。使用HATZFS环境中的Python、PyTorch 2.8.0+cu128和CUDA，不是远程服务器或网页上的大模型在训练。零强迫模拟主要由CPU的NumPy执行，神经网络计算使用GPU。',
 '', '## 实际规模',f'当前图为{nodes}节点、{edges}条无向边；HGT消息传递按双向边执行。HGT两层、隐藏维度32、2个注意力头，属于较小的图网络。节点数不能单独决定显存需求。',
 '', '## 一个种子的历史完整预训练',
 '|阶段|交互步数|记录训练时间 分钟|GPU张量峰值 GiB|','|---|---:|---:|---:|']
for record in history:lines.append(f'|{record["stage"]}|{record["steps"]}|{record["seconds"]/60:.1f}|{record["peak_GPU_allocated_GiB"]:.2f}|')
lines+=['',f'以上四个阶段的记录训练时间相加约{result["sum_historical_stage_seconds"]/3600:.2f}小时，属于种子2026的历史记录；不能用最近排序阶段的秒数替代。各阶段涉及继承和分支，复用这些检查点无需每次重新执行全部预训练。',
 '', '## 最近V7及V8为何快',
 '每种子30周期实际为R排序阶段的600次优化更新，不是30个完整PPO回合。R约15873个可训练参数；A/B及原HGT权重冻结，五个背景的HGT表示缓存后反复使用。V7新增投影、门控和评分头确实反向传播，但不会保存整个HGT的反向激活，也没有新增PPO更新。',
 '|排序方案|周期|优化更新|副本模拟调用|记录训练秒数|GPU张量峰值 GiB|','|---|---:|---:|---:|---:|---:|']
for record in ranking:lines.append(f'|{record["stage"]}|{record["cycles"]}|{record["optimizer_steps"]}|{record["simulation_calls"]}|{record["seconds"]:.1f}|{record["peak_gpu_allocated_GiB"]:.3f}|')
lines+=['', '记录秒数主要为R训练循环及保存，不包含加载模型、生成背景、谱分解、评价和绘图。0.12GiB是PyTorch分配给张量的峰值，不是整个GPU占用；CUDA上下文、缓存、桌面程序等另占显存。',
 '', '## 为什么3000节点不一定耗尽显存',
 '一张3164×32的float32节点隐藏矩阵约0.39MiB。真正的大头包括每条边的注意力与消息、批次中的多个图状态、反向传播激活、优化器状态等。增加层数、隐藏维度、边数、并行环境数和PPO批量都会提高开销。',
 '当前历史完整训练的张量峰值约3.1—3.4GiB，表明现有16GB显存在当前配置下有余量。不能据此保证任意更大架构或更大批次都够用；实际训练快慢也受CPU模拟、数据搬运与更新次数影响。',
 '', '## 结论',
 '最近是在复用预训练控制模型的基础上改进排序学习，既不是从零重训所有强化学习模块，也不是只修改CSV。后续若更改HGT或PPO主体，就需要重新训练相应阶段，预算将回到分钟至小时级。显存尚不是目前已观察到的主要瓶颈，不能把占用更高等同于模型更有研究价值。',
 '', '详细可追溯来源见同目录runtime_evidence.json。']
(OUT/'运行设备与训练时间说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'device':result['device'],'historical_hours':result['sum_historical_stage_seconds']/3600,
 'historical_peak_GiB':max(x['peak_GPU_allocated_GiB'] for x in history),'audit':str(OUT)},ensure_ascii=False))
