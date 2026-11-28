from pathlib import Path
import shutil,json,hashlib,datetime
W=Path(__file__).resolve().parent
DEST=Path('D:/R2Rank/mechanism/04_case_validation_20261103')
PIC=Path('D:/R2Rank/final pic/机制分析')
DOC=Path('D:/R2Rank/final/机制分析')
for p in [DEST,PIC,DOC]:p.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
files=[]
for src in sorted(W.rglob('*')):
 if not src.is_file():continue
 rel=src.relative_to(W)
 if rel.parts[0] in ['qa','__pycache__'] or '__pycache__' in rel.parts:continue
 if src.name.endswith('.part') or '_family.soft.gz' in src.name:continue
 if src.name in ['package_manifest.json']:continue
 dst=DEST/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 a=sha(src);assert a==sha(dst)
 files.append({'file':str(rel),'bytes':src.stat().st_size,'sha256':a})
publication=[]
def copy_public(src,folder):
 dst=folder/src.name
 if dst.exists() and sha(dst)!=sha(src):
  archive=folder/'previous_versions';archive.mkdir(exist_ok=True)
  saved=archive/(dst.stem+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+dst.suffix)
  shutil.copy2(dst,saved)
 shutil.copy2(src,dst);assert sha(src)==sha(dst)
 publication.append({'file':str(dst),'sha256':sha(dst)})
for src in sorted((W/'figures').glob('*')):
 if src.suffix in ['.png','.pdf','.svg'] and '_preview' not in src.stem:copy_public(src,PIC)
for src in sorted((W/'documents').glob('*.docx')):
 copy_public(src,PIC if '图题与图注' in src.name else DOC)
prior=Path('D:/R2Rank/mechanism/03_GO_KEGG_20261103')
for src in sorted((prior/'figures').glob('*')):
 if src.suffix in ['.png','.pdf','.svg'] and '_preview' not in src.stem:copy_public(src,PIC)
for src in sorted((prior/'documents').glob('*.docx')):copy_public(src,PIC if '图题与图注' in src.name else DOC)
index='R2Rank机制分析成稿文件\n\nM1、M2：此前固定mRNA的GO/KEGG结果与基因贡献。\nM3：两个外部血清队列的完整候选评估及组织效应。\nM4：miR-335-5p—MET重点案例。\nM5：前10位miRNA的网络邻居与功能注释。\nSM1、SM2：全部可测固定候选的表达分布。\n\n所有PNG为代码作图，同时提供PDF和SVG矢量版。图题、图注单独保存在Word中。\n表8、表9及写作稿位于 D:/R2Rank/final/机制分析。\n全部真实数据、来源、统计及复现代码位于 D:/R2Rank/mechanism/04_case_validation_20261103。\n主案例与完整复验结果应一起使用；单队列描述性AUC不代表跨队列成功复验。\n'
(PIC/'阅读顺序.txt').write_text(index,encoding='utf-8-sig')
(DOC/'阅读顺序.txt').write_text(index,encoding='utf-8-sig')
manifest={'date':'2026-11-03','source':str(W),'destination':str(DEST),'files':files,'publication_files':publication,'file_count':len(files),'bytes':sum(a['bytes'] for a in files),'source_destination_sha256_verified':True,'excluded':'QA renders, Python cache, large family SOFT downloads and interrupted remainder; complete extracted annotations retained'}
(DEST/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in manifest.items() if k not in ['files','publication_files']},ensure_ascii=False))
