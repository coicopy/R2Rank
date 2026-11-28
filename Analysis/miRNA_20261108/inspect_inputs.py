from pathlib import Path
import sys,gzip,csv,io,json,re
from lxml import html
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B/'dependencies'))
import pandas as pd,numpy as np
R=B/'raw';O=B/'results'
def geo(path):
 meta={}; lines=[];active=False
 with gzip.open(path,'rt',encoding='utf-8') as f:
  for line in f:
   if line.startswith('!series_matrix_table_end'):break
   if active:lines.append(line);continue
   if line.startswith('!series_matrix_table_begin'):active=True;continue
   if line.startswith('!Sample_'):
    row=next(csv.reader([line],delimiter='\t'));k=row[0][8:];c=k;i=1
    while c in meta:i+=1;c=k+'_'+str(i)
    meta[c]=row[1:]
 df=pd.read_csv(io.StringIO(''.join(lines)),sep='\t',index_col=0);df.index=df.index.astype(str)
 m=pd.DataFrame(meta).set_index('geo_accession').loc[df.columns]
 for c in list(m):
  if c.startswith('characteristics_ch1'):
   z=m[c].str.split(': ',n=1,expand=True)
   if z.shape[1]==2 and z[0].nunique()==1:m[z.iloc[0,0]]=z[1]
 return df,m
def platform(path):
 lines=[];active=False
 with gzip.open(path,'rt',encoding='utf-8',errors='replace') as f:
  for l in f:
   if l.startswith('!platform_table_end'):break
   if active:lines.append(l)
   if l.startswith('!platform_table_begin'):active=True
 return pd.read_csv(io.StringIO(''.join(lines)),sep='\t',dtype=str,keep_default_na=False)
if __name__=='__main__':
 for p in R.glob('GSE*gz'):
  d,m=geo(p);m.to_csv(O/(p.name.split('.')[0]+'_metadata.csv'))
  print(p.name,d.shape,'range',np.nanquantile(d.values,[0,.5,.99,1]).round(3).tolist())
  print('tissues',m.get('tissue',m.title).value_counts().to_dict())
  print('candidate rows',d.index[d.index.str.contains('1292|135a|128',case=False)].tolist())
 for name in ['MIR1292_5P','MIR135A_3P','MIR128_1_5P']:
  t=html.fromstring((R/(name+'.html')).read_bytes());rows=[]
  for tr in t.xpath('//table')[-1].xpath('.//tr')[1:]:
   cells=[' '.join(x.text_content().split()) for x in tr.xpath('./td')]
   if len(cells)>=4:rows.append(cells[:4])
  df=pd.DataFrame(rows,columns=['refseq','entrez','symbol','description']);df.to_csv(O/(name+'_targets.csv'),index=False)
  print(name,len(df),df.symbol.nunique(),df.symbol.unique().tolist()[:30])
 for p in R.glob('GPL*.gz'):
  d=platform(p);print(p.name,d.shape,d.columns.tolist())
  if 'miRNA_ID' in d:
   z=d[d.miRNA_ID.str.contains('1292|135a|128')];z.to_csv(O/'GPL15159_candidate_mapping.csv',index=False);print(z.groupby(['miRNA_ID','ACCESSION_STRING']).size().to_string())
