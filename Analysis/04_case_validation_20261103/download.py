from pathlib import Path
import subprocess,time,json,hashlib,concurrent.futures
W=Path(__file__).resolve().parent;O=W/'raw';O.mkdir(parents=True,exist_ok=True)
urls={
'GSE59856_series_matrix.txt.gz':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE59nnn/GSE59856/matrix/GSE59856_series_matrix.txt.gz',
'GSE85589_series_matrix.txt.gz':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE85nnn/GSE85589/matrix/GSE85589_series_matrix.txt.gz',
'GSE62452_series_matrix.txt.gz':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE62nnn/GSE62452/matrix/GSE62452_series_matrix.txt.gz',
'GPL18941_family.soft.gz':'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL18nnn/GPL18941/soft/GPL18941_family.soft.gz',
'GPL19117_family.soft.gz':'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL19nnn/GPL19117/soft/GPL19117_family.soft.gz',
'GPL6244_family.soft.gz':'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6244/soft/GPL6244_family.soft.gz'}
def quote(x):return "'"+str(x).replace("'","''")+"'"
def get(k,u):
 p=O/k;t=time.time()
 if not p.exists():
  for attempt in range(2):
   cmd="[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri "+quote(u)+" -OutFile "+quote(str(p)+'.part')+" -TimeoutSec 55"
   r=subprocess.run(['powershell','-NoProfile','-Command',cmd],capture_output=True)
   if r.returncode==0:Path(str(p)+'.part').replace(p);break
   if attempt==1:print(k,'FAILED',r.stderr.decode(errors='replace')[-300:],flush=True);return {'file':k,'url':u,'status':'failed'}
 print(k,'saved',p.stat().st_size,round(time.time()-t,1),'s',flush=True)
 return {'file':k,'url':u,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'status':'downloaded','retrieval_date':'2026-11-03'}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(lambda kv:get(*kv),urls.items()))
(W/'source_manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
