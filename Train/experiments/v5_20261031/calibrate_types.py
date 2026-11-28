"""A second fixed candidate: preserve reference type rank slots, use V5 within-type order.

No new training, no labels in calibration. Applied uniformly to all 3164 ranks
and seeds, not fitted to any selected cutoff. Keeps V5 raw results separate.
"""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_v5 import preserved_hashes,Data,evaluate_all,write_json,sha,TYPES,np,pd

SOURCE=ROOT/'results/v5_20261031_three_seeds'
OUT=ROOT/'results/v51_20261031_reference_type_calibration'
OUT.mkdir(exist_ok=False)
before=preserved_hashes();write_json(OUT/'preserved_inputs_before.json',before)
data=Data('cpu');scores={};audits=[]
for seed in [2026,2027,2028]:
 source=SOURCE/f'seed{seed}'/'final_components.npz'
 with np.load(source) as z:raw=z['score'].copy();base=z['base'].copy()
 ids=np.arange(data.nodes);ref_order=np.lexsort((ids,-base))
 ref_slots=np.empty(data.nodes,dtype=np.int64);ref_slots[ref_order]=np.arange(data.nodes)
 final_slots=np.empty_like(ref_slots)
 for t in range(3):
  pool=ids[data.true_types==t]
  learned=pool[np.lexsort((pool,-raw[pool]))]
  final_slots[learned]=np.sort(ref_slots[pool])
 order=np.argsort(final_slots);assert len(np.unique(final_slots))==data.nodes
 for t in range(3):
  np.testing.assert_array_equal(np.cumsum(data.true_types[order]==t),np.cumsum(data.true_types[ref_order]==t))
 scores[seed]=-final_slots.astype(float)
 folder=OUT/f'seed{seed}';folder.mkdir()
 np.savez(folder/'calibrated_components.npz',score=scores[seed],V5_raw_score=raw,
   reference_global_slot=ref_slots,calibrated_slot=final_slots)
 audits.append({'seed':seed,'V5_components_sha256':sha(source),'full_ranking_size':data.nodes,
  'reference_type_prefix_counts_preserved_at_every_cutoff':True,
  'reference_prefix_RNA_membership_preserved':False,'learned_order':'V5 within each RNA type',
  'uses_known_labels':False})
write_json(OUT/'protocol.json',{'version':'V5-TC reference-type-slot calibration',
 'source':'V5.0 fixed last-ten-cycle scores','training':'no new parameter updates',
 'scope':'all 3164 nodes; no manually fitted cutoff or class quota',
 'meaning':'AB reference controls type counts in global prefixes; V5 determines identity and order within each type',
 'new_PPO_updates':0,'labels_used_in_calibration':False,
 'analysis_status':'second exploratory candidate proposed after observing V5.0 instability',
 'no_claim_of_independent_confirmation':True,'audits':audits})
evaluate_all(data,scores,OUT)
assert before==preserved_hashes()
write_json(OUT/'preservation_checks.json',{'passed':True,'old_files_unchanged':len(before),'no_input_changes':True})
