"""Local execution of the frozen V6 notebook recipe. Retain both seeds' checkpoints."""
from pathlib import Path
import ast,copy,gc,hashlib,io,json,os,random,shutil,sys,time,zipfile
from collections import defaultdict,Counter
from PIL import Image,ImageDraw
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
project=Path(__file__).resolve().parent
source=project/'kaggle_seg_final_v6'
ROOT=project/'regional_results'/'segmentation_final_v6_local'
ROOT.mkdir(parents=True,exist_ok=True)
runout=ROOT/'runs';runout.mkdir(exist_ok=True)
status=ROOT/'status.json'
if status.exists():raise RuntimeError('Existing V6 local receipt; inspect before another run')
receipt={'status':'initializing','platform':'local RTX 2050','publisher_test_evaluated':False}
def save():
    p=status.with_suffix('.tmp');p.write_text(json.dumps(receipt,indent=2));p.replace(status)
save()
try:
    pre=json.loads((source/'preflight.json').read_text())
    nbpath=source/'seg_final_v6.ipynb'
    assert pre['status']=='ready_to_submit' and pre['smoke']['status']=='passed'
    assert hashlib.sha256(nbpath.read_bytes()).hexdigest()==pre['notebook_sha256']
    nb=json.loads(nbpath.read_text(encoding='utf-8'))
    contract=json.loads((source/'frozen_training_contract.json').read_text())
    trids=contract['training_ids'];vids=contract['validation_ids'];protected=set(contract['excluded_local_ids'])
    assert len(trids)==276 and len(vids)==37 and len(protected)==72
    assert not set(trids)&(set(vids)|protected) and not set(vids)&protected
    assert len(set(trids))==len(trids) and len(set(vids))==len(vids)
    assert torch.cuda.is_available()
    print('CUDA',torch.__version__,torch.cuda.get_device_name(0),flush=True)
    receipt.update(notebook_sha256=pre['notebook_sha256'],train=len(trids),val=len(vids),protected=len(protected),seeds=contract['seeds'],epochs=contract['epochs'],expected_steps=5520)
    (runout/'contract.json').write_text(json.dumps(contract,indent=2))
    bundle=ast.literal_eval(ast.parse(''.join(nb['cells'][2]['source'])).body[0].value)
    # Reuse exact bundled modules, persist them for reproducible inference.
    support=ROOT/'code';support.mkdir(exist_ok=True)
    for name in ['fractureiq/__init__.py','fractureiq/model.py','fractureiq/train.py','fractureiq/data.py']:
        f=support/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(bundle[name],encoding='utf-8')
    sys.path.insert(0,str(support))
    from fractureiq.model import FractureModel
    from fractureiq.train import atomic_checkpoint
    archive=project/'fracatlas_audit/FracAtlas.zip'
    with archive.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==contract['source_md5']
    cp=project/'results_v2/FractureIQ/fractureiq-checkpoints.zip'
    with zipfile.ZipFile(cp) as z:raw=z.read('joint/last.pt')
    assert hashlib.sha256(raw).hexdigest()==contract['init_sha256']
    wrist=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    assert wrist['epoch']==7
    SIZE=512
    helpers=''.join(nb['cells'][4]['source'])
    training=''.join(nb['cells'][6]['source'])
    # Same helper functions, architecture, losses, augmentation and optimization loop as Kaggle.
    for node in ast.parse(helpers).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
            exec(compile(ast.Module(body=[node],type_ignores=[]),'v6_helpers','exec'),globals())
    exec(compile(training,'v6_training','exec'),globals())
    (support/'v6_helpers.py').write_text(helpers,encoding='utf-8')
    (support/'v6_training.py').write_text(training,encoding='utf-8')
    manifest=[json.loads(x) for x in (project/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines()]
    assert Counter(r['split'] for r in manifest)=={'train':348,'val':37}
    by={r['source_image']:r for r in manifest}
    assert set(trids)=={r['source_image'] for r in manifest if r['split']=='train'}-protected
    assert set(vids)=={r['source_image'] for r in manifest if r['split']=='val'}
    with zipfile.ZipFile(archive) as z:
        import csv
        folds={s:[r['image_id'] for r in csv.DictReader(z.read('FracAtlas/Utilities/Fracture Split/'+s+'.csv').decode('utf-8-sig').splitlines())] for s in ['train','valid','test']}
    assert len(folds['test'])==63 and not (set(trids)|set(vids)|protected)&set(folds['test'])
    receipt.update(status='staging',checkpoint_verified=True,source_verified=True,split_verified=True);save()
    def prepare(ids):
        data=[]
        for j in range(0,len(ids),4):
            data += [letterbox(im,m) for _,im,m in native_images(ids[j:j+4])]
        assert len(data)==len(ids) and all(y.sum()>0 for x,y,v in data)
        return data
    tr=prepare(trids);va=prepare(vids);val=[by[n] for n in vids]
    receipt.update(status='training',staged_train=len(tr),staged_val=len(va));save()
    print('V6 LOCAL staged',len(tr),len(va),flush=True)
    all_results=[]
    for sd in contract['seeds']:
        receipt['active_seed']=sd;save()
        all_results.append(fit_seed(sd,tr,va,val,contract['epochs'],runout/f'seed_{sd}'))
        (runout/'summary.json').write_text(json.dumps(all_results,indent=2))
        receipt['completed_seeds']=[r['seed'] for r in all_results];save()
    winner=max(all_results,key=lambda r:(r['best']['dice'],-r['best']['step'],-r['seed']))
    chosen=runout/f"seed_{winner['seed']}"/'best.pt'
    frozen={'seed':winner['seed'],'step':winner['best']['step'],'threshold':contract['threshold'],'development_dice':winner['best']['dice'],'checkpoint_member':str(chosen.relative_to(runout)).replace('\\','/'),'checkpoint_sha256':hashlib.sha256(chosen.read_bytes()).hexdigest(),'publisher_test_evaluated':False,'qualification':'pending separate frozen publisher test; no clinical release'}
    (runout/'frozen_selection.json').write_text(json.dumps(frozen,indent=2))
    # Preserve individual weights and metadata, avoid creating a redundant zip on disk.
    receipt.update(status='completed',active_seed=None,frozen_selection=frozen,checkpoint_files=[str(p.relative_to(ROOT)) for p in runout.glob('seed_*/*.pt')]);save()
    print('V6 LOCAL COMPLETE',frozen,flush=True)
except Exception as e:
    receipt.update(status='failed',error=repr(e));save();raise
finally:
    gc.collect();torch.cuda.empty_cache()
