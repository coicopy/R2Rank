"""第11步：训练完成后评估命中数、精确率及对照方法。"""
from .runtime import *

KS=[100,200,500,900]
def load_labels(data):
    table=pd.read_csv(DATA/'evaluation/known_biomarkers.csv').sort_values('compact_id')
    assert np.array_equal(table.compact_id.to_numpy(),np.arange(data.nodes))
    assert np.array_equal(table.raw_global_id.to_numpy(),data.raw_ids)
    labels=table.known_label.to_numpy(dtype=int)
    assert int(labels.sum())==941
    return labels
def baseline_orders(data):
    table=pd.read_csv(DATA/'evaluation/published_rankings.csv')
    byname=dict(zip(data.mapping.rna_name,data.mapping.compact_id))
    result={}
    for method in ['HATZFS','RDDriver']:
        names=[int(byname[n]) for n in table[method].dropna().astype(str) if n in byname]
        assert len(names)==len(set(names))
        result[method]=np.asarray(names,dtype=int)
    return result
def metrics(method, seed, order, labels, data, origin):
    assert len(set(map(int, order))) == len(order)
    rows = []
    for k in KS:
        if k > len(order):
            continue
        selected = np.asarray(order[:k], dtype=int)
        hits = int(labels[selected].sum())
        record = {'method': method, 'seed': str(seed), 'origin': origin, 'top_k': k,
                  'known_hits': hits, 'known_precision': hits / k,
                  'known_recall': hits / int(labels.sum()), 'known_f1': 2 * hits / (k + int(labels.sum()))}
        for t, name in enumerate(['lncrna', 'mirna', 'mrna']):
            mask = data.true_types[selected] == t
            record[name + '_count'] = int(mask.sum())
            record[name + '_known_hits'] = int(labels[selected][mask].sum())
        rows.append(record)
    return rows


def evaluate_policy(net,out,seed,*unused):
    labels=load_labels(net.graph.data)
    probability,_=initial_probabilities(net)
    order=np.lexsort((np.arange(len(probability)),-probability))
    rows=metrics('pretrained_policy',seed,order,labels,net.graph.data,'after fixed training budget')
    pd.DataFrame(rows).to_csv(out/'policy_metrics.csv',index=False,encoding='utf-8-sig')
