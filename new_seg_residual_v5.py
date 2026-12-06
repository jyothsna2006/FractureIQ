import ast,json,hashlib,pathlib
root=pathlib.Path(__file__).parent
local=root/'local_gpu_preflight'
src=root/'kaggle_seg_dev'; dst=root/'kaggle_seg_residual_v5'; dst.mkdir(exist_ok=True)
nb=json.loads((src/'seg.ipynb').read_text(encoding='utf-8'))
old=(local/'run_preflight.py').read_text(encoding='utf-8')
rc=(local/'run_root_cause_gpu.py').read_text(encoding='utf-8')
def extract(s,names):
    t=ast.parse(s)
    return '\n\n'.join(ast.get_source_segment(s,n) for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names)
helpers=extract(old,{'up','Block','Legacy','New','loss_fn','dice','groups'})+'\n\n'+extract(rc,{'seed','letterbox','native_images','Net','objective','batch_data','evaluate'})
helpers=helpers.replace("PROJECT/'fracatlas_audit/FracAtlas.zip'","archive")
receipt=json.loads((local/'equal_epoch_metrics.json').read_text())
general=json.loads((local/'generalization_metrics.json').read_text())
reserve=general['split']['reserved_dev']
assert len(reserve)==24 and receipt['status']=='completed'
init=r'''
import ast,copy,io,time,gc,random,numpy as np
from torch import nn
import torch.nn.functional as F
from collections import defaultdict
from PIL import Image,ImageDraw
from fractureiq.model import FractureModel
from fractureiq.train import atomic_checkpoint
SIZE=512
assert audit['counts']=={'train':348,'val':37},audit
paths=list(Path('/kaggle/input').rglob('fractureiq-checkpoints.zip'))
assert len(paths)==1,paths
with zipfile.ZipFile(paths[0]) as z: raw=z.read('joint/last.pt')
assert hashlib.sha256(raw).hexdigest()=='2b7ec8ca130eb6b9e582bafd1619a3076936f6717cdfac8c6d6298b134450274'
wrist=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
assert wrist['epoch']==7
print('Verified initialization: frozen wrist joint epoch 8',flush=True)
'''
stage=r'''
# Preserve the local reserved confirmation images, and do not open the publisher test.
reserve=set(RESERVED_IDS)
train=[r for r in rows if r['split']=='train' and r['source_image'] not in reserve]
val=[r for r in rows if r['split']=='val']
assert len(train)==324 and len(val)==37
assert reserve <= {r['source_image'] for r in rows if r['split']=='train'}
assert not reserve & {r['source_image'] for r in train+val}
def prepare(items):
    result=[]
    for j in range(0,len(items),4):
        result += [letterbox(im,m) for _,im,m in native_images([r['source_image'] for r in items[j:j+4]])]
    return result
tr=prepare(train); va=prepare(val)
assert all(y.sum()>0 for x,y,v in tr+va)
runout=ROOT/'runs';runout.mkdir(exist_ok=True)
contract={'scope':'research development on fracture-positive mixed-anatomy images; no clinical release or patient independence claim','train':len(train),'val':len(val),'reserve_excluded':len(reserve),'publisher_test_untouched':63,'init_sha256':hashlib.sha256(raw).hexdigest(),'local_selection_dice':0.5477181614066163,'local_baseline_dice':0.4904306250003477,'local_second_seed_confirmation':'not performed for equal-epoch data scaling','image_size':512,'batch':2,'epochs':20,'seeds':[42,73],'encoder_lr':2e-5,'head_lr':3e-4,'weight_decay':.01,'gradient_clip':5.,'loss':'original balanced focal/Tversky + boundary + dense auxiliary','selection':'maximum mean Dice at fixed .5 threshold on publisher development cohort'}
(runout/'contract.json').write_text(json.dumps(contract,indent=2))
(runout/'audit.json').write_text(json.dumps(audit,indent=2))
(runout/'split.json').write_text(json.dumps({'train':[r['source_image'] for r in train],'val':[r['source_image'] for r in val],'reserve_excluded':sorted(reserve)},indent=2))
print('V5 staged',len(tr),len(va),'reserve excluded',len(reserve),flush=True)
# The initial staging files and archive are redundant after the tensors are built.
shutil.rmtree(out);archive.unlink()
'''
traincode=r'''
# Exact locally tested residual architecture and original optimization recipe.
# Two independent seeds, fixed budgets, no test evaluation or threshold tuning.
all_results=[]
for sd in [42,73]:
    seed(sd);rng=random.Random(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model=Net().cuda()
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');hist=[];best=-1;skips=0
    dest=runout/f'seed_{sd}';dest.mkdir(exist_ok=True)
    start=time.time()
    for epoch in range(20):
        model.train();order=list(range(len(tr)));rng.shuffle(order);ls=[]
        for j in range(0,len(order),2):
            idx=order[j:j+2];x,y,v=batch_data(tr,idx)
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p,l=model(x);loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss)
            scale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(opt);scaler.update();skips+=int(scaler.get_scale()<scale)
            ls.append(float(loss.detach()))
        rec=evaluate(model,va)
        rec['hand_flag_dice']=float(np.mean([d for d,r in zip(rec['per_image_dice'],val) if r['hand']]))
        rec.update(epoch=epoch+1,train_loss=float(np.mean(ls)),amp_skips=skips,elapsed_seconds=round(time.time()-start,1),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        hist.append(rec);print('SEED',sd,{k:v for k,v in rec.items() if k!='per_image_dice'},flush=True)
        state={'model':model.state_dict(),'epoch':epoch,'history':hist,'seed':sd,'contract':contract}
        if rec['dice']>best:
            best=rec['dice'];atomic_checkpoint(state,dest/'best.pt')
        atomic_checkpoint(dict(state,optimizer=opt.state_dict(),scaler=scaler.state_dict()),dest/'last.pt')
        (dest/'history.json').write_text(json.dumps(hist,indent=2))
    all_results.append({'seed':sd,'best':max(hist,key=lambda r:r['dice']),'last':hist[-1]})
    (runout/'summary.json').write_text(json.dumps(all_results,indent=2))
    del model,opt,scaler,state;gc.collect();torch.cuda.empty_cache()
print('V5 complete',[(r['seed'],r['best']['dice']) for r in all_results],flush=True)
shutil.make_archive(str(ROOT/'segmentation-residual-v5-checkpoints'),'zip',runout)
print('Publisher test and local reserve untouched; development only',flush=True)
'''
def cell(s):return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=s.splitlines(keepends=True))
nb['cells'][0]['source']=['FractureIQ V5: scale locally verified 512px residual decoder training; two fixed seeds; 324 training and 37 development images; 24 reserved and 63 publisher test images excluded.']
nb['cells'][1]['source']=[x.replace('FractureIQ_seg_dev','FractureIQ_seg_residual_v5') for x in nb['cells'][1]['source']]
nb['cells']=nb['cells'][:4]+[cell(init+'\n'+helpers),cell('RESERVED_IDS='+repr(reserve)+'\n'+stage),cell(traincode)]
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
# Verify all expected functions exist after extraction, and original local definitions were used.
for name in ['Net','native_images','objective','evaluate','batch_data','letterbox','loss_fn','Legacy','New','Block','up','groups','dice','seed']:
    assert name in {x.name for x in ast.parse(helpers).body if isinstance(x,(ast.ClassDef,ast.FunctionDef))},name
(dst/'seg_residual_v5.ipynb').write_text(json.dumps(nb,indent=1),encoding='utf-8')
meta=json.loads((src/'kernel-metadata.json').read_text())
meta.update(id='sampathk150/fractureiq-segmentation-residual-v5',title='FractureIQ Segmentation Residual V5',code_file='seg_residual_v5.ipynb')
(dst/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
print('V5 notebook compiled; locally tested code extracted unchanged except Kaggle source archive path; reserve retained.')
