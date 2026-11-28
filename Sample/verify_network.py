from pathlib import Path
from collections import Counter
import numpy as np,csv,json,hashlib,copy,time
import os
ROOT=Path(os.environ['R2RANK_ASSETS']).resolve()
LEGACY=ROOT/'data/upstream_network'
import argparse
parser=argparse.ArgumentParser(description='Rebuild the processed graph and N=50 memberships from frozen source tables; no training')
parser.add_argument('--out',type=Path,required=True)
OUT=parser.parse_args().out.resolve();OUT.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
network=ROOT/'final_model/data/network.npz';before=sha(network)
z=np.load(network);A=z['adjacency'].astype(bool);S=z['subgraphs']
specs=[('mi_lnc','mirna','lncrna',1500,0),('mi_m','mirna','mrna',1500,1668),('m_lnc','mrna','lncrna',1668,0),('mi_mi','mirna1','mirna2',1500,1500),('m_m','mrna1','mrna2',1668,1668),('lnc_lnc','lncrna1','lncrna2',0,0)]
raw=np.zeros((4187,4187),bool);rows={};hashes={}
for name,l,r,ol,orr in specs:
 p=LEGACY/f'{name}.csv';hashes[p.name]=sha(p)
 with p.open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
 for record in records:
  a=int(record[l])+ol;b=int(record[r])+orr;raw[a,b]=raw[b,a]=True
 rows[name]=len(records)
active=np.flatnonzero(raw.any(1));left=set(map(int,active));components=[]
for start in active:
 if int(start) not in left:continue
 stack=[int(start)];left.remove(int(start));comp=[]
 while stack:
  v=stack.pop();comp.append(v);new=set(map(int,np.flatnonzero(raw[v])))&left;left-=new;stack.extend(new)
 components.append(comp)
retained=sorted(components[0]);assert len(retained)==max(map(len,components))
assert np.array_equal(retained,z['compact_to_raw'])
assert np.array_equal(raw[np.ix_(retained,retained)],A)
types=np.where(np.array(retained)<1500,'lncrna',np.where(np.array(retained)<1668,'mirna','mrna'))
edge_counts=Counter(tuple(sorted((types[i],types[j]))) for i,j in zip(*np.nonzero(np.triu(A,1))))
source_path=LEGACY/'genenate_subgraph1.py';source=source_path.read_text(encoding='utf-8-sig')
segment=source[source.index('nodes_if_choosed ='):source.index('\nimport pandas as pd',source.index('nodes_if_choosed ='))]
degree=A.sum(1);mapping={raw_id:i for i,raw_id in enumerate(retained)}
namespace={'N':50,'new_sort_nodes':retained,'node_dict':mapping,'node_neigh':{v:[retained[i] for i in np.flatnonzero(A[mapping[v]])] for v in retained},'degree_sorted_nodes':sorted(zip(retained,map(int,degree)),key=lambda x:x[1]),'copy':copy,'print':lambda *a,**kw:None}
started=time.perf_counter();exec(compile(segment,str(source_path),'exec'),namespace)
original=namespace['del_all_graph'];to_compact=lambda rows:np.array([[mapping[v] for v in row] for row in rows],dtype=np.int64)
aligned=[sorted(row,key=lambda v:0 if v<1500 else 1 if v<1668 else 2) for row in original]
assert np.array_equal(to_compact(original),z['subgraphs_original'])
assert np.array_equal(to_compact(aligned),S)
assert all(len(set(row))==50 for row in S)
assert np.array_equal(np.unique(S),np.arange(len(A)))
assert all(np.array_equal(A[np.ix_(row,row)],b) for row,b in zip(S,z['sub_adjacency']))
assert before==sha(network)
counts=np.bincount(S.ravel(),minlength=len(A))
report={'raw_nodes':len(raw),'raw_undirected_edges':int(np.triu(raw,1).sum()),'source_rows':rows,'isolated_nodes':len(raw)-len(active),'nonisolated_component_sizes':sorted(map(len,components),reverse=True),'small_component_nodes_removed':sum(map(len,components))-len(retained),'retained_nodes':len(A),'retained_edges':int(np.triu(A,1).sum()),'node_types':dict(Counter(types)),'edge_types':{'--'.join(k):v for k,v in edge_counts.items()},'symmetric':bool((A==A.T).all()),'self_loops':int(np.trace(A)),'raw_csv_to_frozen_adjacency_exact':True,'original_sampling_segment_replayed':True,'sampling_replay_seconds':time.perf_counter()-started,'initial_subgraphs':len(namespace['all_subgraph']),'retained_subgraphs':len(S),'subgraph_size':50,'original_and_type_aligned_orders_exact':True,'full_node_coverage':True,'membership_min':int(counts.min()),'membership_max':int(counts.max()),'sub_adjacencies_exact':True,'final_network_unchanged':True,'network_sha256':before,'sampling_source_sha256':sha(source_path),'source_csv_sha256':hashes,'edge_difference_vs_paper':{'total':2700,'lncrna_lncrna':{'paper':3601,'public_data':6301},'cause':'Not established; not explained by this study adding edges'},'upstream_expression_processing':'Reported in HATZFS paper; no edgeR or correlation-generation scripts located in supplied repository'}
(OUT/'audit_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
