"""Reproduce original 256-case MiT-B0 with checkpoint retention only; no architecture or recipe change."""
from pathlib import Path
import hashlib,json
p=Path(__file__).with_name('run_scaling.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    for n in sizes:')].replace("'scaling_metrics.tmp'","'retained_repeat.tmp'").replace("'scaling_metrics.json'","'retained_repeat.json'")
# Save only development-selected best and final fixed-budget weights. Do not change training operations.
old="            report['trials'][name]={'n':n,'mode':mode,'seed':sd,'history':hist,'best':max(hist,key=lambda r:r['dice'])};save()"
new="""            best=max(hist,key=lambda r:r['dice'])
            dest=OUT/name;dest.mkdir(parents=True,exist_ok=True)
            if best['step']==step:
                tmp=dest/'best.tmp';torch.save({'model':net.state_dict(),'seed':sd,'step':step,'dice':rec['dice'],'size':SIZE,'threshold':.5},tmp);tmp.replace(dest/'best.pt')
            if step==updates:
                tmp=dest/'last.tmp';torch.save({'model':net.state_dict(),'seed':sd,'step':step,'dice':rec['dice'],'size':SIZE,'threshold':.5},tmp);tmp.replace(dest/'last.pt')
            report['trials'][name]={'n':n,'mode':mode,'seed':sd,'history':hist,'best':best};save()"""
assert old in prefix
prefix=prefix.replace(old,new)
exec(compile(prefix,str(p),'exec'))
OUT=PROJECT/'regional_results'/'segmentation_reduced_mit_b0'
OUT.mkdir(parents=True,exist_ok=True)
previous=json.loads((ROOT/'equal_epoch_metrics.json').read_text())
repeat=json.loads((ROOT/'final_repeat.json').read_text())
ens=json.loads((PROJECT/'segmentation_data_expansion/teacher_ensemble.json').read_text())
assert alltrain[:256]==previous['split']['train_nested']['256'] and dev==previous['split']['selection_dev']
assert not set(alltrain[:256])&(set(reserve)|set(ens['split']['fresh_internal_confirmation'])|set(dev))
report['scope']='exact original reduced-cohort reproduction; no publisher test inference until checkpoint frozen'
report['policy']={'seeds':[42,73],'epochs':20,'steps_per_seed':2560,'eval_every':64,'selection':'highest local development Dice; earliest step then seed42 tie-break','threshold':.5,'reference_reproduction_tolerance':.02,'historical_fixed_step_repeat_gate_passed':repeat['comparison']['passed'],'historical_fixed_step_repeat_delta':repeat['comparison']['delta'],'publisher_test_selection':'paired final comparison only, no tuning; candidate must exceed V4 Dice by >=0.05 and paired bootstrap 95% lower bound >0, recall not worse by >0.02; otherwise keep V4; test used for final comparative selection, not a pristine confirmation of winner','no_clinical_release':True}
report['reference']={'seed42':previous['trials']['equal_epoch_full_256']['best']['dice'],'seed73':repeat['comparison']['seed73_best']}
(OUT/'comparison_contract.json').write_text(json.dumps({'policy':report['policy'],'training_ids':alltrain[:256],'selection_ids':dev,'v4_receipt_sha256':hashlib.sha256((PROJECT/'regional_results/segmentation_roi_v4/fallback_selection.json').read_bytes()).hexdigest(),'source_script_sha256':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2))
save()
try:
    for sd in [42,73]:fit('seed_'+str(sd),256,'full',sd,2560)
    winner=max(report['trials'].values(),key=lambda r:(r['best']['dice'],-r['best']['step'],-r['seed']))
    chosen=OUT/f"seed_{winner['seed']}"/'best.pt'
    report['frozen_selection']={'seed':winner['seed'],'step':winner['best']['step'],'development_dice':winner['best']['dice'],'checkpoint':str(chosen.relative_to(PROJECT)),'sha256':hashlib.sha256(chosen.read_bytes()).hexdigest(),'threshold':.5,'publisher_test_evaluated':False}
    report['reproduction']={str(sd):{'observed':report['trials']['seed_'+str(sd)]['best']['dice'],'historical':report['reference']['seed'+str(sd)],'within_tolerance':abs(report['trials']['seed_'+str(sd)]['best']['dice']-report['reference']['seed'+str(sd)])<=.02} for sd in [42,73]}
    report['status']='completed';save()
    (OUT/'frozen_selection.json').write_text(json.dumps(report['frozen_selection'],indent=2))
    print('RETAINED REPEAT COMPLETE',report['frozen_selection'],report['reproduction'],flush=True)
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
