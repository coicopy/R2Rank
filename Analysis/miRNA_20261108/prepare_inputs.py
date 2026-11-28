"""Prepare frozen public source snapshots for offline reanalysis."""
from inspect_inputs import *
sets=[]
for name in ['MIR1292_5P','MIR135A_3P','MIR128_1_5P']:
 t=html.fromstring((R/(name+'.html')).read_bytes());rows=[]
 for tr in t.xpath('//table')[-1].xpath('.//tr')[1:]:
  cells=[' '.join(x.text_content().split()) for x in tr.xpath('./td')]
  if len(cells)>=4:rows.append(cells[:4])
 d=pd.DataFrame(rows,columns=['refseq','entrez','symbol','description']);d.to_csv(O/(name+'_targets.csv'),index=False);d['set']=name;sets.append(d)
d=pd.concat(sets);d=d[d.symbol.ne('')];d.to_csv(O/'external_predicted_targets_all.csv',index=False)
print('External target transcripts:',len(d))
