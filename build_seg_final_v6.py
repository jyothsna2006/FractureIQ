"""Build and smoke-test final FractureIQ V6; does not modify V5."""
from pathlib import Path
import json,hashlib,sys,os,io,zipfile,shutil,tempfile,subprocess,ast
root=Path(__file__).resolve().parent;local=root/'local_gpu_preflight';dst=root/'kaggle_seg_final_v6';dst.mkdir(exist_ok=True)
status_path=dst/'preflight.json'
report={'status':'building'}
def save():status_path.write_text(json.dumps(report,indent=2))
save()
try:
    old=json.loads((root/'kaggle_seg_residual_v5/seg_residual_v5.ipynb').read_text(encoding='utf-8'))
    eq=json.loads((local/'equal_epoch_metrics.json').read_text());rep=json.loads((local/'final_repeat.json').read_text());ens=json.loads((root/'segmentation_data_expansion/teacher_ensemble.json').read_text())
    assert rep['status']=='completed' and rep['comparison']['passed'] is False
    protected=set(eq['split']['selection_dev'])|set(eq['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert len(protected)==72
    manifest=[json.loads(x) for x in (root/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines()]
    pool={r['source_image'] for r in manifest if r['split']=='train'}
    valids=[r['source_image'] for r in manifest if r['split']=='val']
    base=eq['split']['train_nested']['256'];assert set(base)<=pool-protected and len(base)==256
    trainids=base+sorted(pool-protected-set(base))
    assert len(trainids)==276 and len(valids)==37 and len(set(trainids))==276 and not set(trainids)&(protected|set(valids))
    contract={'scope':'academic research, fracture-positive mixed anatomy, patient independence unverified; no clinical release','train':len(trainids),'val':len(valids),'protected_local':len(protected),'publisher_test_untouched':63,'training_ids':trainids,'validation_ids':valids,'excluded_local_ids':sorted(protected),'source_md5':'fe9da2c7c285915ebee69dfdab8fd396','init_sha256':'2b7ec8ca130eb6b9e582bafd1619a3076936f6717cdfac8c6d6298b134450274','size':512,'batch':2,'epochs':20,'seeds':[42,73],'encoder_lr':2e-5,'head_lr':3e-4,'weight_decay':.01,'gradient_clip':5.,'threshold':.5,'eval_interval':'half epoch and end epoch','selection':'highest publisher development mean Dice across fixed evaluations and two seeds; tie earliest step then seed42','local_replication':rep['comparison'],'exception':'fixed-step replication gate failed by 0.144 pp; academic final candidate selected for evaluation, not declared qualified','local_reserve_caveat':'fresh internal subset was excluded from this model, but not necessarily from previous V5 training; publisher test is primary holdout','v5_comparison_caveat':'V5 used a larger cohort and same backbone; improved augmentation/checkpoint schedule does not guarantee improvement'}
    def cell(s):return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=s.splitlines(keepends=True))
    nb=old;nb['cells'][0]['source']=['FractureIQ Final V6: exact local full-image augmentation, two seeds, 276 training/37 development, all 72 local evaluation images excluded. Publisher test sealed. Fixed-step local repeat failed; academic candidate only.']
    nb['cells'][1]['source']=[x.replace('FractureIQ_seg_residual_v5','FractureIQ_seg_final_v6') for x in nb['cells'][1]['source']]
    # Reuse the exact model/loss/preprocessing implementations from V5; only data order, independent augmentation and evaluation schedule change.
    helpers=''.join(old['cells'][4]['source'])
    stage='CONTRACT='+repr(contract)+r'''
contract=CONTRACT
assert audit['counts']=={'train':348,'val':37}
by={r['source_image']:r for r in rows}
trids=contract['training_ids'];vids=contract['validation_ids']
assert set(trids)=={r['source_image'] for r in rows if r['split']=='train'}-set(contract['excluded_local_ids'])
assert set(vids)=={r['source_image'] for r in rows if r['split']=='val'}
assert not set(trids)&set(vids)
def prepare(ids):
    result=[]
    for j in range(0,len(ids),4):
        result += [letterbox(im,m) for _,im,m in native_images(ids[j:j+4])]
    assert len(result)==len(ids) and all(y.sum()>0 for x,y,v in result)
    return result
tr=prepare(trids);va=prepare(vids);val=[by[n] for n in vids]
runout=ROOT/'runs';runout.mkdir(exist_ok=True)
(runout/'contract.json').write_text(json.dumps(contract,indent=2))
(runout/'audit.json').write_text(json.dumps(audit,indent=2))
print('V6 staged',len(tr),len(va),'protected',len(contract['excluded_local_ids']),flush=True)
shutil.rmtree(out);archive.unlink()
'''
    train=r'''
def fit_seed(sd,tr,va,val,epochs,dest,save_weights=True):
    seed(sd);rng=random.Random(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model=Net().cuda()
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');hist=[];best=-1.;skips=0;step=0;losses=[]
    dest.mkdir(exist_ok=True,parents=True);start=time.time()
    assert len(tr)%2==0
    per_epoch=len(tr)//2
    for epoch in range(epochs):
        order=list(range(len(tr)));rng.shuffle(order)
        for j in range(0,len(order),2):
            batch=[]
            for i in order[j:j+2]:
                x,y,v=tr[i]
                # Exactly one RNG draw per image, matching the strongest local experiment.
                if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
                batch.append((x,y,v))
            x,y,v=batch_data(batch,[0,1]);model.train();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p,l=model(x);loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss)
            scale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(opt);scaler.update();skips+=int(scaler.get_scale()<scale)
            step+=1;losses.append(float(loss.detach()))
            if (j//2+1) not in {max(1,per_epoch//2),per_epoch}:continue
            rec=evaluate(model,va)
            hands=[d for d,r in zip(rec['per_image_dice'],val) if r['hand']]
            rec['hand_flag_dice']=float(np.mean(hands)) if hands else None
            rec.update(epoch=epoch+1,step=step,train_loss=float(np.mean(losses[-64:])),amp_skips=skips,elapsed_seconds=round(time.time()-start,1),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            hist.append(rec);print('SEED',sd,{k:v for k,v in rec.items() if k!='per_image_dice'},flush=True)
            if rec['dice']>best:
                best=rec['dice']
                if save_weights:atomic_checkpoint({'model':model.state_dict(),'epoch':epoch,'step':step,'seed':sd,'contract':contract,'history':hist},dest/'best.pt')
            (dest/'history.json').write_text(json.dumps(hist,indent=2))
    if save_weights:atomic_checkpoint({'model':model.state_dict(),'epoch':epochs-1,'step':step,'seed':sd,'contract':contract,'history':hist},dest/'last.pt')
    result={'seed':sd,'best':max(hist,key=lambda r:r['dice']),'last':hist[-1]}
    del model,opt,scaler;gc.collect();torch.cuda.empty_cache();return result
'''
    finish=r'''
all_results=[]
for sd in contract['seeds']:
    all_results.append(fit_seed(sd,tr,va,val,contract['epochs'],runout/f'seed_{sd}'))
    (runout/'summary.json').write_text(json.dumps(all_results,indent=2))
winner=max(all_results,key=lambda r:(r['best']['dice'],-r['best']['step'],-r['seed']))
chosen=runout/f"seed_{winner['seed']}"/'best.pt'
frozen={'seed':winner['seed'],'step':winner['best']['step'],'threshold':contract['threshold'],'development_dice':winner['best']['dice'],'checkpoint_member':str(chosen.relative_to(runout)).replace('\\','/'),'checkpoint_sha256':hashlib.sha256(chosen.read_bytes()).hexdigest(),'publisher_test_evaluated':False,'qualification':'pending separate frozen publisher test; no clinical release'}
(runout/'frozen_selection.json').write_text(json.dumps(frozen,indent=2))
shutil.make_archive(str(ROOT/'segmentation-final-v6-checkpoints'),'zip',runout)
print('V6 COMPLETE',frozen,flush=True)
'''
    nb['cells']=nb['cells'][:4]+[cell(helpers),cell(stage),cell(train),cell(finish)]
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    (dst/'seg_final_v6.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf-8')
    meta=json.loads((root/'kaggle_seg_residual_v5/kernel-metadata.json').read_text())
    meta.update(id='sampathk150/fractureiq-segmentation-final-v6',title='FractureIQ Segmentation Final V6',code_file='seg_final_v6.ipynb')
    (dst/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    (dst/'frozen_training_contract.json').write_text(json.dumps(contract,indent=2))
    report.update(status='smoke_testing',train=276,val=37,protected=72,notebook_sha256=hashlib.sha256((dst/'seg_final_v6.ipynb').read_bytes()).hexdigest());save()
    # Local execution of the notebook's exact model and training function. No persistent trained smoke weights.
    import torch,random,copy,gc,time,numpy as np
    from PIL import Image,ImageDraw
    from collections import defaultdict
    from torch import nn
    import torch.nn.functional as F
    bundle=ast.literal_eval(ast.parse(''.join(nb['cells'][2]['source'])).body[0].value)
    with tempfile.TemporaryDirectory(prefix='v6_smoke_',dir=local) as temp:
        tmp=Path(temp)
        for name in ['fractureiq/__init__.py','fractureiq/model.py','fractureiq/train.py','fractureiq/data.py']:
            f=tmp/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(bundle[name],encoding='utf-8')
        sys.path.insert(0,str(tmp))
        from fractureiq.model import FractureModel
        from fractureiq.train import atomic_checkpoint
        archive=root/'fracatlas_audit/FracAtlas.zip'
        with archive.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==contract['source_md5']
        cp=root/'results_v2/FractureIQ/fractureiq-checkpoints.zip'
        with zipfile.ZipFile(cp) as z:raw=z.read('joint/last.pt')
        assert hashlib.sha256(raw).hexdigest()==contract['init_sha256']
        wrist=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);SIZE=512
        # Skip notebook Kaggle path bootstrap, but execute exact helper definitions unchanged.
        tree=ast.parse(helpers)
        ns=globals()
        for node in tree.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'v6_helpers','exec'),ns)
        exec(compile(train,'v6_training','exec'),ns)
        smoke_train=[letterbox(im,m) for _,im,m in native_images(trainids[:8])]
        # Training-only sample evaluation, not touching local reserved or publisher validation/test.
        smoke_eval=[letterbox(im,m) for _,im,m in native_images(trainids[8:12])]
        result=fit_seed(73,smoke_train,smoke_eval,[{'hand':0}]*4,1,tmp/'run',False)
        assert result['last']['step']==4 and np.isfinite(result['last']['dice'])
        report['smoke']={'status':'passed','steps':4,'train':8,'training_only_eval':4,'peak_mib':result['last']['peak_allocated_mib'],'dice_diagnostic_only':result['last']['dice']}
        sys.path.remove(str(tmp))
    report['status']='ready_to_submit';save();print('V6 SMOKE PASSED',report,flush=True)
except Exception as e:
    report.update(status='failed',error=repr(e));save();raise
