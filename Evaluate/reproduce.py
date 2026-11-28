"""Offline reproduction of frozen R2Rank results. No optimization or downloads."""
from pathlib import Path
import argparse, collections, hashlib, json, platform, sys
import numpy as np
import pandas as pd
from scipy import stats

import os
ROOT=Path(os.environ['R2RANK_ASSETS']).resolve()
MODEL=ROOT/'final_model'
METHODS=['R2Rank','HATZFS','RDDriver','PageRank','HWVoteRank','GenHITS','IDME','IMaxDriver','NIBNA','LPDriver']
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def bh(p):
    p=np.asarray(p);o=np.argsort(p,kind='stable');q=np.empty(len(p));q[o]=np.minimum(1,np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q
def inputs():
    m=pd.read_csv(MODEL/'data/rna_mapping.csv').sort_values('compact_id').reset_index(drop=True)
    y=pd.read_csv(MODEL/'data/evaluation/known_biomarkers.csv').sort_values('compact_id').reset_index(drop=True)
    assert m.rna_name.equals(y.rna_name) and int(y.known_label.sum())==941
    assert m.compact_id.tolist()==list(range(3164))
    return m,y
def export(out):
    m,_=inputs();z=[np.load(MODEL/f'saved_models/seed{s}/final_components.npz') for s in range(2026,2031)]
    base=z[0]['base'];assert all(np.array_equal(t['base'],base) for t in z)
    score=base+np.mean([t['correction'] for t in z],axis=0)
    order=np.lexsort((m.compact_id.to_numpy(),-score));f=m.iloc[order].copy();f['rank']=np.arange(1,len(f)+1);f['ranking_score']=score[order]
    expected=pd.read_csv(MODEL/'results/R2Rank_full_ranking.csv').sort_values('rank')
    assert f.rna_name.tolist()==expected.rna_name.tolist()
    np.testing.assert_allclose(f.ranking_score,expected.ranking_score,rtol=0,atol=2e-15)
    f.to_csv(out/'R2Rank_reconstructed_ranking.csv',index=False)
    return f
def evaluate(out,f):
    m,y=inputs();names=set(m.rna_name);positive=set(y.loc[y.known_label.eq(1),'rna_name']);kinds=dict(zip(m.rna_name,m.rna_type))
    raw=pd.read_csv(MODEL/'data/evaluation/published_rankings_all_methods.csv')
    rankings={'R2Rank':f.rna_name.tolist()};scope=[]
    for method in METHODS[1:]:
        col=next(c for c in raw if c.lower()==method.lower())
        seq=raw[col].dropna().astype(str).str.strip().tolist();assert len(seq)==len(set(seq))
        rankings[method]=[n for n in seq if n in names]
        scope.append({'method':method,'released':len(seq),'in_network':len(rankings[method]),'outside_network':sum(n not in names for n in seq)})
    rows=[];hitsets={}
    for method,seq in rankings.items():
        assert len(seq)>=500
        for k in range(1,501):
            h=sum(n in positive for n in seq[:k]);p=float(stats.hypergeom.sf(h-1,len(m),len(positive),k))
            rows.append(dict(method=method,top_k=k,hits=h,precision=h/k,recall=h/941,f1=2*h/(k+941),enrichment_p=p))
        for k in [200,500]:hitsets[method,k]=set(seq[:k])&positive
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'ranking_curves.csv',index=False)
    pd.DataFrame(scope).to_csv(out/'candidate_scope.csv',index=False)
    assert metrics.query("method=='R2Rank' and top_k in [100,200,500]").hits.tolist()==[82,147,239]
    expected=pd.read_csv(ROOT/'results/figures/all_curves.csv')
    for method in METHODS:
        a=expected[(expected.scope=='projected3164')&(expected.method==method)&(expected.replicate==('fused' if method=='R2Rank' else 'released'))&(expected.top_k<=500)].sort_values('top_k')
        b=metrics[metrics.method==method].sort_values('top_k');np.testing.assert_array_equal(a.hits,b.hits)
    seedrows=[]
    for s in range(2026,2031):
        sf=pd.read_csv(MODEL/f'saved_models/seed{s}/rna_ranking.csv').sort_values('rank')
        for k in [100,200,500]:
            h=int(sf.head(k).rna_name.isin(positive).sum());seedrows.append(dict(seed=s,top_k=k,hits=h,precision=h/k,recall=h/941,f1=2*h/(k+941)))
    sd=pd.DataFrame(seedrows);sd.to_csv(out/'seed_metrics.csv',index=False)
    values=sd[sd.top_k==500].hits.to_numpy();assert list(values)==[241,239,241,240,239]
    tests=[]
    for method in METHODS[1:]:
        h=int(metrics[(metrics.method==method)&(metrics.top_k==500)].iloc[0].hits);t=stats.ttest_1samp(values,h)
        tests.append(dict(method=method,baseline_hits=h,mean_hits=float(values.mean()),difference_hits=float(values.mean()-h),t=float(t.statistic),p=float(t.pvalue)))
    p=np.array([v['p'] for v in tests]);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum(1,np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))))
    for t,v in zip(tests,q):t['p_holm']=float(v)
    ts=pd.DataFrame(tests);ts.to_csv(out/'Table_S3_statistics.csv',index=False)
    old=pd.read_csv(ROOT/'results/tables/ttest_Top500.csv').set_index('method').loc[ts.method]
    np.testing.assert_allclose(ts.p_holm,old.p_holm,rtol=1e-10)
    overlaps=[];members=[]
    for k in [200,500]:
        union=set.union(*(hitsets[m,k] for m in METHODS));counts=collections.Counter()
        for name in sorted(union):
            methods=tuple(m for m in METHODS if name in hitsets[m,k]);counts[methods]+=1
            members.append(dict(top_k=k,rna=name,methods=';'.join(methods)))
        unique=len(hitsets['R2Rank',k]-set.union(*(hitsets[m,k] for m in METHODS[1:])))
        assert (len(union),unique)==({200:(482,52),500:(746,45)}[k])
        for ms,c in counts.items():overlaps.append(dict(top_k=k,methods=';'.join(ms),exclusive_count=c))
    pd.DataFrame(overlaps).to_csv(out/'exclusive_intersections.csv',index=False);pd.DataFrame(members).to_csv(out/'intersection_members.csv',index=False)
    return rankings
def zero_forcing(out,rankings):
    m,_=inputs();a=np.load(MODEL/'data/network.npz')['adjacency'].astype(bool)
    assert np.array_equal(a,a.T) and not np.diag(a).any() and int(a.sum()/2)==77258
    neighbors=[np.flatnonzero(row) for row in a];lookup=dict(zip(m.rna_name,m.compact_id))
    def run(seq):
        black=np.zeros(len(a),bool);remaining=a.sum(1).astype(int);active=[];trace=[];witness=[]
        def add(v,q):
            black[v]=True
            for u in neighbors[v]:
                remaining[u]-=1
                if black[u] and remaining[u]==1:q.append(int(u))
            if remaining[v]==1:q.append(v)
        for v in seq:
            if black[v]:continue
            active.append(int(v));queue=collections.deque();add(int(v),queue)
            while queue:
                u=queue.popleft()
                if black[u] and remaining[u]==1:
                    v=int(neighbors[u][~black[neighbors[u]]][0]);witness.append([u,v]);add(v,queue)
            trace.append(dict(active_selections=len(active),covered=int(black.sum()),propagated=int(black.sum())-len(active)))
            if black.all():break
        return active,trace,witness
    alltr=[];end=[]
    seqs={m:[int(lookup[x]) for x in rankings[m]] for m in ['R2Rank','HATZFS']}
    for s in range(2026,2031):seqs[str(s)]=pd.read_csv(MODEL/f'saved_models/seed{s}/rna_ranking.csv').sort_values('rank').compact_id.tolist()
    for name,seq in seqs.items():
        active,tr,witness=run(seq);alltr.extend(dict(method=name,**r) for r in tr)
        end.append(dict(method=name,**tr[-1]));write(out/f'control_certificate_{name}.json',{'active_nodes':active,'forces':witness,'closure_size':tr[-1]['covered']})
    tr=pd.DataFrame(alltr);ep=pd.DataFrame(end);tr.to_csv(out/'control_trajectories.csv',index=False);ep.to_csv(out/'control_endpoints.csv',index=False)
    assert tr[(tr.method=='R2Rank')&(tr.active_selections==500)].covered.item()==719
    assert tr[(tr.method=='HATZFS')&(tr.active_selections==500)].covered.item()==605
    assert ep[ep.method=='R2Rank'].active_selections.item()==2155
    assert ep[ep.method=='HATZFS'].active_selections.item()==887
    assert ep[ep.method.isin([str(s) for s in range(2026,2031)])].active_selections.tolist()==[2154,2154,2152,2160,2157]
def biology(out):
    # Recalculate tests from the frozen processed values, with no external requests.
    bio=ROOT/'biology/04_case_validation_20261103/results'
    x=pd.read_csv(bio/'miRNA_top10_expression_long.csv');rows=[]
    for cohort,ds in x.groupby('dataset'):
        group=[]
        for rna,df in ds.groupby('rna'):
            case=df[df.group=='Pancreatic cancer'].expression.dropna();control=df[df.group=='Healthy control'].expression.dropna()
            if len(case) and len(control):
                p=stats.mannwhitneyu(case,control,alternative='two-sided',method='asymptotic').pvalue
                group.append(dict(dataset=cohort,rna=rna,n_case=len(case),n_control=len(control),p=float(p)))
        for v,q in zip(group,bh([v['p'] for v in group])):v['q_top10']=float(q)
        rows.extend(group)
    serum=pd.DataFrame(rows);serum.to_csv(out/'serum_top10_tests.csv',index=False)
    key=serum[(serum.dataset=='GSE85589')&(serum.rna=='hsa-miR-335-5p')].iloc[0]
    assert (key.n_case,key.n_control)==(88,19)
    np.testing.assert_allclose(key.q_top10,4.347436483329e-4,rtol=1e-10)
    g=pd.read_csv(ROOT/'biology/03_GO_KEGG_20261103/results/all_tested_terms.csv')
    g['p_recomputed']=stats.hypergeom.sf(g.overlap_x-1,g.background_annotated_N,g.background_term_M,g.candidate_annotated_n)
    np.testing.assert_allclose(g.p_recomputed,g.p_raw,rtol=1e-9,atol=1e-15)
    for _,ix in g.groupby(['candidate_set','source']).groups.items():
        np.testing.assert_allclose(bh(g.loc[ix,'p_recomputed']),g.loc[ix,'q_BH'],rtol=1e-9,atol=1e-14)
    g[(g.candidate_set=='Top100')&g.q_BH.lt(.05)].to_csv(out/'GO_Top100_significant.csv',index=False)
    assert len(g[(g.candidate_set=='Top100')&g.q_BH.lt(.05)])==4
def verify_manifest():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf8'))
    for item in manifest['files']:
        p=ROOT/item['path'];assert p.is_file(),p
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],p
    return len(manifest['files'])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    count=verify_manifest();f=export(out);rankings=evaluate(out,f);zero_forcing(out,rankings);biology(out)
    import scipy
    report={'passed':True,'verified_files':count,'nodes':3164,'edges':77258,'known_reference':941,'top100_200_500_hits':[82,147,239],'full_coverage_active_selections':2155,'training_updates':0,'downloads':0,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'platform':platform.platform()}
    write(out/'verification_report.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
