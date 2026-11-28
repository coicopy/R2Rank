"""统一操作入口。默认只读取保存结果，训练写入新的runs目录。"""
from pathlib import Path
import argparse,os,sys,subprocess
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description='R2Rank：参考与续程引导的RNA排序')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='重建五种子排名、检查独立性与候选模拟')
    sub.add_parser('plot',help='从保存结果重建论文图与表')
    bench=sub.add_parser('benchmark',help='九种公开方法的总体和分类型性能比较')
    bench.add_argument('--out',type=Path)
    rank=sub.add_parser('train-r',help='冻结A/B，重新训练30周期排序模型R')
    rank.add_argument('--seed',type=int,choices=range(2026,2031),default=2026)
    rank.add_argument('--cycles',type=int,default=30)
    rank.add_argument('--out',type=Path)
    pre=sub.add_parser('train-policies',help='训练共享基础、类型预热和A/B策略')
    pre.add_argument('--seed',type=int,choices=range(2026,2031),default=2026)
    pre.add_argument('--stage',choices=['base','typed','A','B','all'],default='all')
    pre.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.command=='verify':
        from .verify import main as verify
        return verify()
    if a.command=='plot':
        from .paper_results import main as plot
        return plot()
    if a.command=='benchmark':
        from .performance_benchmark import main as benchmark
        return benchmark(a.out)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    if a.command=='train-r':
        out=(a.out or ROOT/'runs'/f'ranker_seed{a.seed}_{stamp}').resolve()
        if out.exists():raise FileExistsError(f'请使用新的输出目录：{out}')
        from .train_ranker import main as train
        sys.argv=['train-r','--seed',str(a.seed),'--cycles',str(a.cycles),'--out',str(out)]
        return train()
    stage_modules={'base':('train_shared_base','shared_base',10),'typed':('train_type_warmup','type_warmup',30),
                   'A':('train_reference_a','reference_A',30),'B':('train_reference_b','reference_B',30)}
    out=(a.out or ROOT/'runs'/f'pretraining_seed{a.seed}_{stamp}').resolve()
    if out.exists():raise FileExistsError(f'请使用新的输出目录：{out}')
    out.mkdir(parents=True)
    stages=list(stage_modules) if a.stage=='all' else [a.stage]
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONPATH']=str(ROOT/'src')
    if a.stage=='all':env['RNA_MODELS_DIR']=str(out/'models')
    for stage in stages:
        name,role,episodes=stage_modules[stage]
        target=(out/'models/pretrained'/f'seed{a.seed}'/role) if a.stage=='all' else out/role
        code=f'from rna_controlrank.{name} import main; main()'
        subprocess.run([sys.executable,'-B','-X','utf8','-c',code,'--seed',str(a.seed),'--episodes',str(episodes),'--out',str(target)],env=env,cwd=ROOT,check=True)
