"""Final segmentation candidate repeat. Preserve original metrics; no saved model weights."""
from pathlib import Path
p=Path(__file__).with_name('run_scaling.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    for n in sizes:')].replace("'scaling_metrics.tmp'","'final_repeat.tmp'").replace("'scaling_metrics.json'","'final_repeat.json'")
exec(compile(prefix,str(p),'exec'))
previous=json.loads((ROOT/'equal_epoch_metrics.json').read_text())
original=previous['trials']['equal_epoch_full_256']
ens=json.loads((PROJECT/'segmentation_data_expansion/teacher_ensemble.json').read_text())
assert alltrain[:256]==previous['split']['train_nested']['256'] and dev==previous['split']['selection_dev']
assert not set(alltrain[:256])&(set(reserve)|set(ens['split']['fresh_internal_confirmation'])|set(dev))
report['scope']='final candidate replication on the same selection-dev cohort, no reserved or publisher evaluation'
report['policy']={'seed':73,'epochs':20,'updates':2560,'fixed_checkpoint_step':2240,'minimum_fixed_step_dice':.45,'maximum_drop_from_original_fixed_step':.05,'report_best_secondary':True,'note':'fixed checkpoint picked by original seed42 dev; replicate with seed73; no holdout tuning'}
report['reference']={'best':original['best']['dice'],'best_step':original['best']['step'],'final':original['history'][-1]['dice']}
save()
try:
    fit('repeat_full_256',256,'full',73,2560)
    t=report['trials']['repeat_full_256'];r=next(v for v in t['history'] if v['step']==2240);b=report['reference']['best']
    report['comparison']={'fixed_step':2240,'seed42':b,'seed73':r['dice'],'delta':r['dice']-b,'seed73_best':t['best']['dice'],'seed73_best_step':t['best']['step'],'seed73_final':t['history'][-1]['dice'],'passed':bool(r['dice']>=.45 and r['dice']>=b-.05)}
    report['status']='completed';report['decision']='candidate eligible for final Kaggle recipe; independent evaluation still required' if report['comparison']['passed'] else 'replication gate not met; do not claim reproducible improvement';save();print('FINAL REPEAT',report['comparison'],flush=True)
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
