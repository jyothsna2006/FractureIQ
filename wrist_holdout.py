import json,pathlib
root=pathlib.Path(__file__).parent
src=root/'kaggle_wrist'; dst=root/'kaggle_wrist_holdout'; dst.mkdir(exist_ok=True)
n=json.loads((src/'FractureIQ_GPU_Readiness.ipynb').read_text(encoding='utf-8'))
def cell(s): return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=s.splitlines(keepends=True))
setup=''.join(n['cells'][1]['source']).replace("ROOT=Path('/kaggle/working/FractureIQ')","ROOT=Path('/kaggle/working/FractureIQ_wrist_holdout')")
evaluate="""from fractureiq.data import read_manifest,audit,Xrays,collate
from fractureiq.model import FractureModel
from fractureiq.train import evaluate
from torch.utils.data import DataLoader
import zipfile,random,numpy as np
paths=list(Path('/kaggle/input').rglob('fractureiq-checkpoints.zip'))
assert len(paths)==1, paths
with zipfile.ZipFile(paths[0]) as z:
    raw=z.read('joint/last.pt')
    history=json.loads(z.read('joint/history.json'))
p=ROOT/'frozen_joint_epoch8.pt'; p.write_bytes(raw)
ck=torch.load(p,map_location='cpu',weights_only=True)
assert ck['epoch']==7 and ck['size']==512 and ck['variant']=='legacy' and ck['task']=='joint'
assert len(history)==8 and history[-1]['epoch']==8
val=history[-1]['val']['overall']
assert val['accuracy']>=.90 and val['sensitivity']>=.90 and val['specificity']>=.85 and val['f1']>=.85 and val['auroc']>=.90 and val['ap50']>=.75
threshold=history[-1]['val']['classification_threshold']
assert abs(threshold-.8802083134651184)<1e-7
manifests=[m for m in Path('/kaggle/input').rglob('manifest.jsonl') if hashlib.sha256(m.read_bytes()).hexdigest()==ck['manifest_sha256']]
assert len(manifests)==1, 'Frozen manifest not found or ambiguous; do not substitute data'
manifest=manifests[0]
rows=read_manifest(manifest)
from collections import Counter
assert dict(Counter(r['split'] for r in rows))=={'train':9635,'val':901,'test':748}
assert not audit(rows)['errors']
test=[r for r in rows if r['split']=='test']
assert all(r['region']=='wrist' and r['age_group']=='pediatric' for r in test)
assert not ({r['patient_id'] for r in test}&{r['patient_id'] for r in rows if r['split']!='test'})
freeze={'checkpoint':'joint/last.pt, epoch 8','selection':'Last completed joint epoch meets all preregistered validation targets; selected before opening holdout','checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'manifest_sha256':ck['manifest_sha256'],'classification_threshold':threshold,'test_n':len(test),'scope':'pediatric wrist research only'}
(ROOT/'frozen_contract.json').write_text(json.dumps(freeze,indent=2))
print(freeze,flush=True)
random.seed(42); np.random.seed(42); torch.manual_seed(42)
device=torch.device('cuda')
model=FractureModel(pretrained=False,variant='legacy').to(device)
model.load_state_dict(ck['model'])
train=[r['label'] for r in rows if r['split']=='train']
pos_weight=train.count(0)/train.count(1)
loader=DataLoader(Xrays(test,512,augment=False),batch_size=4,shuffle=False,num_workers=2,collate_fn=collate)
report=evaluate(model,loader,device,task='joint',threshold=threshold,select_threshold=False,pos_weight=pos_weight)
(ROOT/'evaluation.json').write_text(json.dumps(report,indent=2))
m=report['overall']; print({k:v for k,v in m.items() if k!='roc'},flush=True)
gates={k:bool(m[k]>=v) for k,v in {'accuracy':.90,'sensitivity':.90,'specificity':.85,'f1':.85,'auroc':.90,'ap50':.75}.items()}
(ROOT/'gate_results.json').write_text(json.dumps(gates,indent=2)); print(gates,flush=True)
print('No retraining, no threshold retuning, no adult or clinical release claim.',flush=True)
"""
n['cells']=[dict(cell_type='markdown',metadata={},source=['Frozen wrist holdout evaluation only. Epoch 8 checkpoint and threshold selected using validation results before accessing the held-out 748 images. No training.']),cell(setup),n['cells'][2],cell(evaluate)]
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code': compile(''.join(c['source']),str(i),'exec')
(dst/'wrist_holdout.ipynb').write_text(json.dumps(n,indent=1),encoding='utf-8')
m=json.loads((src/'kernel-metadata.json').read_text())
m.update(id='sampathk150/fractureiq-wrist-frozen-holdout-v1',title='FractureIQ Wrist Frozen Holdout V1',code_file='wrist_holdout.ipynb',kernel_sources=['sampathk150/fractureiq-wrist-gpu-readiness-v2'])
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print('Frozen evaluation notebook compiled.')
