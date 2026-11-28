from pathlib import Path
import json,csv,urllib.request,time,hashlib,subprocess
W=Path(__file__).resolve().parent
I=W/'inputs' if (W/'inputs').exists() else Path('D:/R2Rank/mechanism/02_identity_mapping_20261102')
O=W/'raw_verified';O.mkdir(parents=True,exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
bg=read(I/'functional_background_mapped.csv')
def gene_id(r):return r['ensembl_gene_id'] or r['approved_symbol']
background=[gene_id(r) for r in bg]
assert len(background)==len(set(background))==2305
def request(name,url,payload=None):
 p=O/(name+'.json')
 if p.exists():return json.loads(p.read_text(encoding='utf-8'))
 if payload is not None:(O/(name+'_request.json')).write_text(json.dumps(payload,indent=2),encoding='utf-8')
 t=time.time()
 def quote(s):return "'"+str(s).replace("'","''")+"'"
 cmd="[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri "+quote(url)+" -TimeoutSec 55 -OutFile "+quote(p)
 if payload is not None:cmd+=" -Method Post -ContentType 'application/json' -InFile "+quote(O/(name+'_request.json'))
 subprocess.run(['powershell','-NoProfile','-Command',cmd],check=True,capture_output=True)
 data=p.read_bytes()
 obj=json.loads(data);p.write_bytes(data)
 print(name,'saved',len(data),'bytes',round(time.time()-t,2),'seconds',flush=True)
 return obj
base='https://biit.cs.ut.ee/gprofiler/api/'
request('data_versions',base+'util/data_versions/?organism=hsapiens')
for label in ['Top100','Top50','Top200','background']:
 query=background if label=='background' else [gene_id(r) for r in read(I/f'mRNA_{label}_mapped.csv')]
 assert set(query)<=set(background)
 payload={'organism':'hsapiens','query':query,'sources':['GO:BP','GO:MF','GO:CC','KEGG'],'background':background,'domain_scope':'custom_annotated','numeric_ns':'ENTREZGENE_ACC','ordered':False,'all_results':True,'no_iea':False,'no_evidences':label=='background','significance_threshold_method':'fdr','user_threshold':0.05}
 obj=request(label,base+'gost/profile/',payload)
 print(label,'result_count',len(obj.get('result',[])),'meta_keys',list(obj.get('meta',{})),flush=True)
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.json')}
(W/'download_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
