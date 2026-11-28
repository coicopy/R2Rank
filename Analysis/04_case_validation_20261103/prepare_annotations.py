"""Re-extract only complete platform annotation tables from GEO SOFT.
Already archived TSVs permit offline reproduction; truncated remainder of a
family transfer is never used as expression data.
"""
from pathlib import Path
import gzip,io,csv,hashlib,json
W=Path(__file__).resolve().parent
for acc,expected in [('GPL18941',2555),('GPL19117',36353),('GPL6244',33297)]:
 out=W/'raw'/f'{acc}_annotation.tsv'
 if out.exists():continue
 src=W/'raw'/f'{acc}_family.soft.gz'
 if not src.exists():src=Path(str(src)+'.part')
 lines=[];active=False;complete=False
 with gzip.open(src,'rt',encoding='utf-8') as f:
  for line in f:
   if line.startswith('!platform_table_end'):complete=True;break
   if active:lines.append(line)
   if line.startswith('!platform_table_begin'):active=True
 if not complete:raise RuntimeError('Incomplete annotation section: '+acc)
 rows=list(csv.reader(lines,delimiter='\t'))
 assert len(rows)-1==expected
 with out.open('w',encoding='utf-8',newline='') as f:csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
print('Complete annotation tables ready.')
