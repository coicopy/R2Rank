from pathlib import Path
import urllib.request, urllib.parse, json, hashlib, concurrent.futures, datetime
BASE=Path(__file__).resolve().parent
RAW=BASE/'raw'; RAW.mkdir(exist_ok=True,parents=True)
OUT=BASE/'results'; OUT.mkdir(exist_ok=True)
MODEL=Path(r'D:\R2Rank   final\final_model')
def hashes():
    return {str(p.relative_to(MODEL)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in MODEL.rglob('*') if p.is_file()}
if not (BASE/'model_hashes_before.json').exists():
    (BASE/'model_hashes_before.json').write_text(json.dumps(hashes(),indent=2),encoding='utf-8')
protocol={'date':'2026-11-08','candidates':['hsa-miR-1292-5p','hsa-miR-135a-3p','hsa-miR-128-1-5p'],
 'focus':'hsa-miR-1292-5p','model':'read-only, no training or ranking changes',
 'tissue_datasets_to_audit':['GSE60978','GSE60979','GSE41372'],
 'selection':'Only pancreatic ductal tumour samples versus appropriate nonmalignant pancreatic tissue; do not label all periampullary tumours as PDAC.',
 'identifiers':'MIMAT and mature sequence, no precursor substitution; unsupported probes unavailable, not zero.',
 'expression':'Use submitter processed data after scale audit; one fixed candidate family BH per dataset. All-mature-human-miRNA BH separately as sensitivity. No cross-platform pooling. Report effect size and bootstrap CI.',
 'matching':'Only explicitly shared patient identifiers permit within-patient miRNA/mRNA correlations; tumour-only analysis avoids case-control-driven correlations.',
 'target_set':'Externally predicted miRDB score>80 targets from MSigDB, not experimentally validated. Focus on all available miR-1292-5p genes before choosing illustrations; network overlap marked, not independent evidence.',
 'sequence_analysis':'Canonical seed scan in annotated 3-prime UTRs. Thermodynamic duplex prediction is exploratory, no disease proof. Matched random and seed-mutant controls. Freeze sequences and random seed before scoring.',
 'random_seed':20261108,'success':'No predetermined positive result. Existing serum data are reused audit evidence. External data provenance may overlap historical network/literature sources; independent samples are not a guaranteed model holdout.'}
(BASE/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
jobs={}
for g in ['GSE60978','GSE60979','GSE41372']:
    prefix=g[:-3]+'nnn'
    jobs[g+'_matrix.txt.gz']=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{g}/matrix/{g}_series_matrix.txt.gz'
for acc in ['MIMAT0005943','MIMAT0004595','MIMAT0026477']:
    jobs[acc+'.html']='https://www.mirbase.org/mature/'+acc
jobs['MI0006433.html']='https://www.mirbase.org/hairpin/MI0006433'
jobs['aliases.txt.gz']='https://www.mirbase.org/download/CURRENT/aliases.txt.gz'
jobs['mature.fa.gz']='https://www.mirbase.org/download/CURRENT/mature.fa.gz'
for name in ['MIR1292_5P','MIR135A_3P','MIR128_1_5P']:
    jobs[name+'.html']='https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/'+name+'.html'
for query,label in [('("miR-1292" OR "miR-1292-5p") AND (pancreatic OR pancreas OR PDAC)','1292_pancreas'),('"miR-135a-3p" AND (pancreatic OR pancreas OR PDAC)','135a_pancreas'),('"miR-128-1-5p" AND (pancreatic OR pancreas OR PDAC)','128_pancreas')]:
    jobs['epmc_'+label+'.json']='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({'query':query,'format':'json','pageSize':100,'resultType':'core'})
jobs['135a_primary.html']='https://www.oncotarget.com/article/19591/text/'
jobs['Namkung_primary.html']='https://onlinelibrary.wiley.com/doi/10.1111/jgh.13253'
jobs['128_primary.xml']='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11214275/fullTextXML'
def get(item):
    name,url=item;p=RAW/name
    try:
        if not p.exists():
            req=urllib.request.Request(url,headers={'User-Agent':'R2Rank-research-audit/1.0'})
            with urllib.request.urlopen(req,timeout=50) as r: data=r.read()
            p.write_bytes(data)
        data=p.read_bytes()
        return {'file':name,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'status':'downloaded','date':'2026-11-08'}
    except Exception as e:return {'file':name,'url':url,'status':'failed','error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    receipts=list(pool.map(get,jobs.items()))
(BASE/'sources.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2),encoding='utf-8')
for r in receipts: print(r['file'],r['status'],r.get('bytes',r.get('error')))
