from pathlib import Path
R=Path('D:/R2Rank');D=Path(__file__).resolve().parent
t=(R/'experiments/v107_20261031/run_v107.py').read_text(encoding='utf-8').replace('V10.7','V10.8').replace('results/v107_20261031_preflight/preflight_checks.json','results/v108_20261031_preflight/preflight_checks.json')
t=t.replace('from joint_layer import JointProjector','from joint_layer import JointProjector\nfrom full_pool import pack_pool,value as full_value,equivalence')
t=t.replace("CONFIG['new_validation_backgrounds_used_in_training']=False", "CONFIG['new_validation_backgrounds_used_in_training']=False\nCONFIG['training_mode']='600 full-pool updates; exact mean of original panel objectives'\nCONFIG['pair_occurrences_per_update']=10673\nCONFIG['pair_occurrences_per_seed']=6403800\nCONFIG['panel_pass_equivalents']=600\nCONFIG['same_pair_access_budget_as_V107']=False")
t=t.replace('def loss_fn(net,e,types):','def panel_loss(net,e,types):',1)
t=t.replace('def step(net,optimizer,e,types,con):','''def loss_fn(net,e,types):
    return full_value(net()[1],net.scale,net.pool)

def step(net,optimizer,e,types,con):''')
t=t.replace('out=args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)', 'out=args.out;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);run_start=time.perf_counter()')
t=t.replace('    for net in nets.values():net.configure_projection(con)', '''    for net in nets.values():
        net.configure_projection(con);net.pool=pack_pool(examples,types,graph.device)
        assert len(net.pool['target'])==10673
    pool=nets[2026].pool
    old.pd.DataFrame({'first':pool['first'].cpu().numpy(),'second':pool['second'].cpu().numpy(),'target':pool['target'].cpu().numpy(),'coefficient':pool['weight'].cpu().numpy(),'panel':pool['panel']}).to_csv(out/'full_pool.csv',index=False)
    preparation_seconds=time.perf_counter()-run_start''')
t=t.replace("        semantic=[]\n        for q", "        equivalence_before=equivalence(nets[2026],examples,types,panel_loss)\n        semantic=[]\n        for q",1)
t=t.replace("        net.load_state_dict(snap);old.assert_frozen(frozen,sources)","        equivalence_after=equivalence(net,examples,types,panel_loss)\n        save(out/'global_loss_gradient_equivalence.json',{'passed':True,'before_updates':equivalence_before,'after_updates':equivalence_after})\n        net.load_state_dict(snap);old.assert_frozen(frozen,sources)")
t=t.replace("'reliability_semantics_passed':True", "'full_pool_loss_and_gradient_match':True,'reliability_semantics_passed':True")
a="""                for e in examples[cycle*10:(cycle+1)*10]:
                    for _ in range(2):logs.append({'cycle':cycle+1,**step(net,opt,e,types,con)})"""
b="""                for update in range(20):
                    logs.append({'cycle':cycle+1,'optimizer_step':len(logs)+1,'pair_occurrences':10673,**step(net,opt,None,types,con)})"""
assert a in t;t=t.replace(a,b)
t=t.replace("'seconds':time.perf_counter()-start,\n                'max_ordinal_violation'", "'seconds':time.perf_counter()-start,'pair_occurrences':len(logs)*10673,'panels_averaged_each_update':300,\n                'max_ordinal_violation'")
t=t.replace("    assert before==old.harness.preserved_hashes();save(out/'preservation_checks.json',{'passed':True,'files_unchanged':len(before)})", "    assert before==old.harness.preserved_hashes();save(out/'preservation_checks.json',{'passed':True,'files_unchanged':len(before)})\n    save(out/'runtime_and_budget.json',{'mode':args.mode,'preparation_seconds':preparation_seconds,'whole_run_seconds':time.perf_counter()-run_start,'train_pair_occurrences_per_seed':6403800 if args.mode=='train' else 0,'train_pair_occurrences_five_seeds':32019000 if args.mode=='train' else 0,'previous_V107_pair_occurrences_per_seed':21346,'pair_access_ratio':300,'new_simulation_bank_generated':False,'includes_old_pretraining':False})")
(D/'run_v108.py').write_text(t,encoding='utf-8')
for name in ['joint_layer.py']:(D/name).write_bytes((R/f'experiments/v107_20261031/{name}').read_bytes())
for name in ['report.py','audit_control.py']:
    s=(R/f'experiments/v107_20261031/{name}').read_text(encoding='utf-8').replace('v107_20261031','v108_20261031').replace('V10.7','V10.8').replace('V10_7','V10_8')
    if name=='audit_control.py':s=s.replace('results/v106_20261031_five_seeds','results/v107_20261031_five_seeds').replace('V10.6','V10.7').replace('==2282','==2289')
    (D/name).write_text(s,encoding='utf-8')
print('V10.8 independent files generated')
