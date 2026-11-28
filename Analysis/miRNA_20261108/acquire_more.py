from pathlib import Path
import urllib.request,urllib.parse,concurrent.futures,json,hashlib
B=Path(__file__).resolve().parent; R=B/'raw'
jobs={
 'mature.fa':'https://www.mirbase.org/download/CURRENT/mature.fa',
 'aliases.txt':'https://www.mirbase.org/download/CURRENT/aliases.txt',
 'miRNA.dat':'https://www.mirbase.org/download/CURRENT/miRNA.dat',
 'GSE41372_miRNA.txt.gz':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41372/matrix/GSE41372-GPL16142_series_matrix.txt.gz',
 'GSE41372_mRNA.txt.gz':'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41372/matrix/GSE41372-GPL6244_series_matrix.txt.gz',
}
for p in ['GPL15159','GPL16142']:
 jobs[p+'.soft.gz']=f'https://ftp.ncbi.nlm.nih.gov/geo/platforms/{p[:-3]}nnn/{p}/soft/{p}_family.soft.gz'
jobs['GPL14550.platform.txt']='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL14550&targ=self&form=text&view=full'
for pmc in ['PMC5642539','PMC11214275','PMC6684759']:
 jobs[pmc+'.xml']=f'https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML'
def get(item):
 name,url=item;p=R/name
 try:
  if not p.exists():
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'R2Rank-research-audit/1.0'}),timeout=45) as r:d=r.read()
   p.write_bytes(d)
  d=p.read_bytes();return dict(file=name,url=url,bytes=len(d),sha256=hashlib.sha256(d).hexdigest(),status='downloaded',date='2026-11-08')
 except Exception as e:return dict(file=name,url=url,status='failed',error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as p:rs=list(p.map(get,jobs.items()))
(B/'sources_more.json').write_text(json.dumps(rs,indent=2),encoding='utf-8')
for r in rs:print(r['file'],r['status'],r.get('bytes',r.get('error')))
