"""Archive unchanged project inputs; no training or ranking modification."""
from pathlib import Path
import shutil,hashlib,json
W=Path(__file__).resolve().parent;P=Path('D:/R2Rank');S=W/'inputs/snapshots';S.mkdir(parents=True,exist_ok=True)
paths={
 'R2Rank_full_ranking.csv':P/'final_model/results/R2Rank_full_ranking.csv',
 'network.npz':P/'final_model/data/network.npz',
 'functional_background_mapped.csv':P/'mechanism/02_identity_mapping_20261102/functional_background_mapped.csv',
 'background.json':P/'mechanism/03_GO_KEGG_20261103/raw_verified/background.json',
 'published_rankings_all_methods.csv':P/'data/evaluation/published_rankings_all_methods.csv'}
for name in ['__init__.py','runtime.py','environment.py']:paths['core_source/'+name]=P/'final_model/core_source'/name
rows=[]
for name,src in paths.items():
 dst=S/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 sha=hashlib.sha256(src.read_bytes()).hexdigest();assert sha==hashlib.sha256(dst.read_bytes()).hexdigest()
 rows.append({'original':str(src),'snapshot':str(dst.relative_to(W)),'sha256':sha})
(S/'snapshot_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print('Archived unchanged inputs:',len(rows))
