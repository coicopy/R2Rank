from pathlib import Path
import shutil,json,hashlib
B=Path(__file__).resolve().parent
DEST=Path(r'D:\R2Rank   final\validation\miRNA_20261108')
if DEST.exists():raise RuntimeError('Destination already exists; refusing to overwrite existing research.')
files=[p for p in B.iterdir() if p.is_file() and p.suffix.lower() in {'.py','.json','.html','.txt'}]
files += [p for sub in ['results','figures','raw'] for p in (B/sub).iterdir() if p.is_file() and p.name!='GPL14550.soft.gz' and p.suffix!='.pkl']
manifest=[]
for p in files:
 rel=p.relative_to(B);out=DEST/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,out)
 with p.open('rb') as f:a=hashlib.file_digest(f,'sha256').hexdigest()
 with out.open('rb') as f:b=hashlib.file_digest(f,'sha256').hexdigest()
 assert a==b;manifest.append(dict(file=rel.as_posix(),bytes=p.stat().st_size,sha256=b))
(DEST/'delivery_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Exported and hash-verified',len(manifest),'files;',round(sum(x['bytes'] for x in manifest)/1024/1024,1),'MiB')
print(str(DEST))
