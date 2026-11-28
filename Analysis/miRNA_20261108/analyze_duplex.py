"""Exploratory RNA--RNA pairing; no docking or disease-causality claim."""
from inspect_inputs import *
import RNA
from collections import Counter
RNA.cvar.temperature=37.0
def bh(p):
 p=np.asarray(p,float);o=np.argsort(p);a=np.empty_like(p);a[o]=np.minimum(1,np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return a
def rc(s):return s.translate(str.maketrans('ACGU','UGCA'))[::-1]
ids=pd.read_csv(O/'identity_audit.csv');seqs=dict(zip(ids.miRNA,ids.sequence))
seqs['hsa-miR-335-5p']='UCAAGAGCAAUAACGAAAAAUGU'
sets={'MIR1292_5P':'hsa-miR-1292-5p','MIR135A_3P':'hsa-miR-135a-3p','MIR128_1_5P':'hsa-miR-128-1-5p'}
targets=pd.read_csv(O/'external_predicted_targets_all.csv',dtype=str)
targets=pd.concat([targets,pd.DataFrame([dict(set='POSITIVE_RELATIONSHIP_CONTROL',refseq='NM_000245',symbol='MET',entrez='4233')])],ignore_index=True)
sets['POSITIVE_RELATIONSHIP_CONTROL']='hsa-miR-335-5p'
utr=pd.read_csv(O/'refseq_3UTR_sequences.csv').set_index('refseq')
method=dict(tool='ViennaRNA Python RNA.duplexfold',version=RNA.__version__,temperature_C=37,method_change='RNAduplex used instead of RNAhybrid; both are exploratory intermolecular secondary-structure tools, not interchangeable scores.',window='40 nt each side of canonical site, clipped to UTR boundaries',seed_sites='8mer, 7mer-m8, 7mer-A1; each site classified once by strongest canonical type',controls='Target site 3-base seed mutation; 1000 seed-preserving mononucleotide flank shuffles per unique local window for focus miRNA; exact GC/base composition and site position retained. Not a disease-association test.',null_scope='Conditional on already predicted, seed-bearing local windows; does not correct target-set selection, transcript redundancy or account for dinucleotides/accessibility.',rna_lengths='Current 22 nt primary and historical 25 nt sensitivity for miR-1292-5p',not_modeled='AGO, cellular abundance, UTR isoform usage, intermolecular accessibility/opening cost, protein structure; no 3D docking',random_seed=20261108)
(B/'duplex_method_amendment.json').write_text(json.dumps(method,indent=2),encoding='utf-8')
def scan(s,m):
 m8=rc(m[1:8]);a1=rc(m[1:7])+'A';out=[];covered=set()
 for match in re.finditer('(?='+m8+'A)',s):
  i=match.start();out.append((i,8,'8mer'));covered.add((i,7));covered.add((i+1,7))
 for pattern,typ in [(m8,'7mer-m8'),(a1,'7mer-A1')]:
  for match in re.finditer('(?='+pattern+')',s):
   i=match.start()
   if (i,7) not in covered:out.append((i,7,typ))
 return sorted(out)
def fold(m,w):
 d=RNA.duplexfold(m,w);a,b=d.structure.split('&');start=d.i-len(a);st=[];pairs={}
 for j,c in enumerate(a):
  if c=='(':st.append(start+j)
 for j,c in enumerate(b):
  if c==')':pairs[st.pop()]=d.j-1+j
 assert not st
 for i,j in pairs.items():assert 0<=i<len(m) and 0<=j<len(w) and m[i]+w[j] in ['AU','UA','GC','CG','GU','UG']
 return dict(energy=float(d.energy),structure=d.structure,miRNA_start=start+1,miRNA_end=d.i,target_start=d.j,target_end=d.j+len(b)-1),pairs
# Known synthetic perfect complement validates coordinate reconstruction before biological scans.
d,p=fold(seqs['hsa-miR-1292-5p'],rc(seqs['hsa-miR-1292-5p']))
assert len(p)==22 and all(p[i]==21-i for i in range(22))
rows=[];summary=[]
for _,t in targets.iterrows():
 name=sets[t['set']];m=seqs[name];r=utr.loc[t.refseq];s=r.utr_sequence;sites=scan(s,m)
 summary.append(dict(miRNA=name,gene=t.symbol,current_refseq_gene=r.gene,refseq_version=r.version,utr_length=len(s),n_canonical_sites=len(sites)))
 for pos,n,typ in sites:
  lo=max(0,pos-40);hi=min(len(s),pos+n+40);w=s[lo:hi];a=pos-lo
  res,p=fold(m,w)
  # In canonical sites, miRNA nt2 pairs with the last seed-complementary base.
  last=a+(6 if typ in ['8mer','7mer-m8'] else 5)
  end=8 if typ!='7mer-A1' else 7
  expected={k:last-(k-1) for k in range(1,end)}
  kept=sum(p.get(k)==v for k,v in expected.items())
  row=dict(miRNA=name,gene=t.symbol,refseq=t.refseq,refseq_version=r.version,utr_site_start_1based=pos+1,transcript_site_start_1based=int(r.cds_end)+pos+1,site_type=typ,site_sequence=s[pos:pos+n],window_start_1based=lo+1,window_sequence=w,site_offset_0based=a,canonical_seed_pairs_in_unconstrained_optimum=kept,expected_seed_pairs=len(expected),canonical_seed_retained=kept==len(expected),**res)
  rows.append(row)
allsite=pd.DataFrame(rows);pd.DataFrame(summary).to_csv(O/'canonical_seed_scan_transcripts.csv',index=False);allsite.to_csv(O/'canonical_seed_sites_all.csv',index=False)
focus=allsite[allsite.miRNA.eq('hsa-miR-1292-5p')].copy();cache={};controls=[];nulls=[]
rng=np.random.default_rng(20261108)
for ix,row in focus.iterrows():
 w=row.window_sequence;a=int(row.site_offset_0based);n=len(row.site_sequence);key=(w,a,n)
 if key not in cache:
  keyid=f'window_{len(cache)+1:03d}';wt,p=fold(seqs['hsa-miR-1292-5p'],w)
  # Mutate three seed-complementary target positions to the corresponding miRNA base (mismatch).
  last=a+(6 if row.site_type in ['8mer','7mer-m8'] else 5);mut=list(w)
  for k in [2,3,4]:mut[last-(k-1)]=seqs['hsa-miR-1292-5p'][k]
  mut=''.join(mut);mutres,_=fold(seqs['hsa-miR-1292-5p'],mut)
  old,_=fold('UGGGAACGGGUUCCGGCAGACGCUG',w)
  inds=[i for i in range(len(w)) if not a<=i<a+n];flanks=np.array([w[i] for i in inds]);energies=[]
  for rep in range(1000):
   shuffled=list(w)
   for i,c in zip(inds,rng.permutation(flanks)):shuffled[i]=str(c)
   sh=''.join(shuffled);assert Counter(sh)==Counter(w) and sh[a:a+n]==w[a:a+n]
   en=float(RNA.duplexfold(seqs['hsa-miR-1292-5p'],sh).energy);energies.append(en);nulls.append(dict(window_id=keyid,replicate=rep+1,energy=en))
  emp=(1+sum(e<=wt['energy']+1e-9 for e in energies))/1001
  rec=dict(window_id=keyid,wt_energy=wt['energy'],seed_mutant_sequence=mut,seed_mutant_energy=mutres['energy'],mutant_minus_WT=mutres['energy']-wt['energy'],historical25_energy=old['energy'],shuffle_mean=float(np.mean(energies)),shuffle_p_conditional=emp,shuffle_q05=float(np.quantile(energies,.05)),shuffle_q95=float(np.quantile(energies,.95)))
  cache[key]=rec;controls.append(rec)
 for k,v in cache[key].items():focus.loc[ix,k]=v
ctrl=pd.DataFrame(controls)
if len(ctrl):
 ctrl['shuffle_q_unique_windows']=bh(ctrl.shuffle_p_conditional)
 focus=focus.merge(ctrl[['window_id','shuffle_q_unique_windows']],on='window_id',validate='many_to_one')
ctrl.to_csv(O/'1292_unique_window_controls.csv',index=False);focus.to_csv(O/'1292_duplex_with_controls.csv',index=False);pd.DataFrame(nulls).to_csv(O/'1292_shuffle_energies.csv',index=False)
print('Scanned transcripts by miRNA:',pd.DataFrame(summary).groupby('miRNA').agg(transcripts=('refseq_version','size'),genes=('gene','nunique'),canonical_sites=('n_canonical_sites','sum')).to_string())
print('1292 unique windows',len(ctrl),'retained seed rows',int(focus.canonical_seed_retained.sum()))
print(focus[['gene','refseq_version','site_type','energy','canonical_seed_retained','mutant_minus_WT','shuffle_p_conditional','shuffle_q_unique_windows']].to_string(index=False))
