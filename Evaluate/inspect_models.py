"""Read-only CPU checkpoint audit. Does not instantiate an optimizer."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import os
ROOT=Path(os.environ['R2RANK_ASSETS']).resolve()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in range(2026,2031):
        paths={
          'A':ROOT/f'final_model/frozen_AB/seed{seed}/reference_A/checkpoint.pt',
          'B':ROOT/f'final_model/frozen_AB/seed{seed}/reference_B/checkpoint.pt',
          'prior':ROOT/f'implementation/results/v101_20261031_five_seeds/seed{seed}/checkpoint.pt',
          'D':ROOT/f'final_model/saved_models/seed{seed}/checkpoint.pt'}
        for role,path in paths.items():
            ck=torch.load(path,map_location='cpu',weights_only=True);state=ck['head' if role=='D' else 'model']
            for key,v in state.items():
                if torch.is_tensor(v):assert bool(torch.isfinite(v).all()),(path,key)
            if role=='D':
                assert state['trunk.0.weight'].shape==(64,47)
                count=sum(v.numel() for k,v in state.items() if k.endswith(('.weight','.bias')))
                assert count==4836
                z=np.load(ROOT/f'final_model/saved_models/seed{seed}/final_components.npz')
                np.testing.assert_array_equal(state['base'].numpy(),z['base'])
            else:
                # HGT skip gates and relation priorities are learned parameters too.
                count=sum(v.numel() for k,v in state.items() if k.endswith(('.weight','.bias')) or k in ['type_bias','log_reference_scale'] or '.skip.' in k or '.p_rel.' in k)
                assert count=={'A':62514,'B':63667,'prior':15873}[role]
            rows.append({'seed':seed,'role':role,'file':path.relative_to(ROOT).as_posix(),'parameter_tensor_elements':count,'finite':True})
    report={'passed':True,'device':'cpu','training_updates':0,'checkpoints':rows,'torch':torch.__version__}
    (a.out/'model_inspection.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
