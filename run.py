"""Portable non-training entry points for R2Rank."""
from pathlib import Path
import argparse,os,subprocess,sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['reproduce','network','inspect-models'])
    p.add_argument('--assets',type=Path,required=True,help='Extracted reproducibility archive directory')
    p.add_argument('--out',type=Path,required=True,help='New output directory')
    a=p.parse_args();assets=a.assets.resolve();out=a.out.resolve()
    if not (assets/'MANIFEST.json').is_file() or not (assets/'final_model').is_dir():
        p.error('--assets must contain MANIFEST.json and final_model/. Extract the full archive first.')
    if out.exists():p.error('--out already exists. Choose a new directory.')
    if out.is_relative_to(assets):p.error('--out must be outside the preserved asset package.')
    scripts={'reproduce':'Evaluate/reproduce.py','network':'Sample/verify_network.py','inspect-models':'Evaluate/inspect_models.py'}
    root=Path(__file__).resolve().parent
    env=os.environ.copy();env['R2RANK_ASSETS']=str(assets);env['PYTHONDONTWRITEBYTECODE']='1'
    return subprocess.call([sys.executable,'-B','-X','utf8',str(root/scripts[a.command]),'--out',str(out)],env=env)

if __name__=='__main__':sys.exit(main())
