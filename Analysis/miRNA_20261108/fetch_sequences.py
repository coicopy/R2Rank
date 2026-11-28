from inspect_inputs import *
import urllib.request,urllib.parse,time,hashlib
sets=[]
for name in ['MIR1292_5P','MIR135A_3P','MIR128_1_5P']:
 d=pd.read_csv(O/(name+'_targets.csv'),keep_default_na=False);d['set']=name;sets.append(d)
targets=pd.concat(sets);targets=targets[targets.symbol.ne('')];targets.to_csv(O/'external_predicted_targets_all.csv',index=False)
ids=sorted(set(targets.refseq)|{'NM_000245'})
receipts=[]
for n in range(0,len(ids),25):
 subset=ids[n:n+25];p=R/f'refseq_batch_{n//25}.gb'
 url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?'+urllib.parse.urlencode({'db':'nuccore','id':','.join(subset),'rettype':'gb','retmode':'text'})
 try:
  if not p.exists():
   with urllib.request.urlopen(url,timeout=45) as r:data=r.read()
   p.write_bytes(data);time.sleep(.4)
  receipts.append(dict(file=p.name,url=url,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),requested_accessions=subset,status='downloaded'))
  print(p.name,len(p.read_bytes()),flush=True)
 except Exception as e:receipts.append(dict(file=p.name,url=url,status='failed',error=str(e)));print(str(e),flush=True)
(B/'sequence_sources.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8')
from Bio import SeqIO
rows=[]
for p in R.glob('refseq_batch_*.gb'):
 for rec in SeqIO.parse(p,'genbank'):
  cds=[f for f in rec.features if f.type=='CDS']; genes=[f.qualifiers.get('gene',[''])[0] for f in rec.features if f.type=='gene']
  if len(cds)!=1:continue
  end=int(cds[0].location.end);utr=str(rec.seq)[end:].upper().replace('T','U')
  if not utr or set(utr)-set('ACGU'):continue
  rows.append(dict(refseq=rec.id.split('.')[0],version=rec.id,gene=genes[0] if genes else '',length=len(rec.seq),cds_end=end,utr_length=len(utr),utr_sequence=utr,description=rec.description))
pd.DataFrame(rows).to_csv(O/'refseq_3UTR_sequences.csv',index=False)
print('RefSeq records with coding endpoint and 3UTR:',len(rows),'requested:',len(ids))
# Named releases provide archival sequence evidence; no inference from changing CURRENT URL.
for fn in ['mature.fa.gz','aliases.txt.gz']:
 url='https://ftp.ebi.ac.uk/pub/databases/mirbase/22.1/'+fn;p=R/('mirbase22.1_'+fn)
 try:
  if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=30).read())
  print('archive',fn,len(p.read_bytes()))
 except Exception as e:print('archive failed',fn,str(e))
