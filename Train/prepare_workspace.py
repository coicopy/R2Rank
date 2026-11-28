"""Prepare a new historical training workspace. Does not run training."""
from pathlib import Path
import argparse,shutil,hashlib,json

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();assets=a.assets.resolve();out=a.out.resolve()
    src=assets/'implementation';code=Path(__file__).resolve().parent
    if not src.is_dir():parser.error('The asset package does not contain implementation/.')
    if out.exists():parser.error('Choose a new, nonexisting output directory.')
    if out.is_relative_to(assets) or out.is_relative_to(code.parent):parser.error('Use a working directory outside the repository and asset package.')
    manifest=json.loads((assets/'MANIFEST.json').read_text(encoding='utf8'))
    for record in manifest['files']:
        if record['path'].startswith('implementation/'):
            assert digest(assets/record['path'])==record['sha256'],record['path']
    shutil.copytree(src,out,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for folder in ['src','experiments']:
        shutil.copytree(code/folder,out/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    count=0
    for f in src.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':
            relative=f.relative_to(src);source=(code/relative if (code/relative).is_file() else f)
            assert digest(out/relative)==digest(source),relative;count+=1
    report={'prepared_files_verified':count,'training_executed':False,'model_updates':0}
    (out/'workspace_preparation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
