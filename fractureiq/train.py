import argparse, json, random, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score,roc_curve,brier_score_loss,accuracy_score,f1_score,confusion_matrix
from .data import read_manifest,audit,Xrays,collate
from .model import FractureModel,losses

def atomic_checkpoint(state,path):
    temporary=path.with_suffix('.pending')
    torch.save(state,temporary)
    temporary.replace(path)

def iou(b,g):
    lo=np.maximum(b[:2],g[:2]); hi=np.minimum(b[2:],g[2:]); inter=np.maximum(hi-lo,0).prod(); return float(inter/max(1e-9,np.prod(b[2:]-b[:2])+np.prod(g[2:]-g[:2])-inter))
def detection_metrics(detections, ground, threshold, score_floor=0.):
    n=sum(map(len,ground.values()))
    if not n:return None, None, None, None
    used=defaultdict(set); tp=[]; fp=[]; overlaps=[]
    for score,k,b in sorted(detections,key=lambda v:-v[0]):
        if score < score_floor: continue
        options=[(iou(b,g),j) for j,g in enumerate(ground[k]) if j not in used[k]]
        match=max(options,default=(0,-1)); hit=match[0]>=threshold
        if hit:
            used[k].add(match[1]); overlaps.append(match[0])
        tp.append(int(hit)); fp.append(int(not hit))
    if not tp:return 0., 0., 0., None
    t=np.cumsum(tp); f=np.cumsum(fp); recall=t/n; precision=t/(t+f)
    ap = float(np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)]))
    return ap, float(precision[-1]), float(recall[-1]), float(1-np.mean(overlaps)) if overlaps else None

def ap50(detections, ground):
    return detection_metrics(detections, ground, .5)[0]
def summarize(items, threshold=.5):
    y=[x['label'] for x in items if x['label'] is not None]; p=[x['prob'] for x in items if x['label'] is not None]; result={'images':len(items),'classification_n':len(y)}
    if y:
        pred=np.array(p)>=threshold; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        conf=np.array(p); sel=(conf<=.35)|(conf>=.65); result['score_threshold_coverage']=float(sel.mean()); result['selective_accuracy']=float(accuracy_score(np.array(y)[sel],pred[sel])) if sel.any() else None; result.update(accuracy=float(accuracy_score(y,pred)),sensitivity=float(tp/(tp+fn)) if tp+fn else None,specificity=float(tn/(tn+fp)) if tn+fp else None,f1=float(f1_score(y,pred,zero_division=0)),auroc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,confusion={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)})
        result["precision"] = float(tp/(tp+fp)) if tp+fp else None
        result["recall"] = result["sensitivity"]
        result["brier_score"] = float(brier_score_loss(y, p))
        if len(set(y)) == 2:
            fpr, tpr, _ = roc_curve(y, p)
            result["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    ground={i:x['gt'] for i,x in enumerate(items) if x['gt'] is not None}; det=[(score,i,np.array(b)) for i in ground for score,b in items[i]['det']]; result.update(detection_n=len(ground),ap50=ap50(det,ground))
    aps = [detection_metrics(det, ground, threshold)[0] for threshold in np.linspace(.5,.95,10)]
    _, precision, recall, error = detection_metrics(det, ground, .5, .5)
    result.update(map50_95=float(np.mean(aps)) if aps[0] is not None else None,
                  detection_precision=precision,detection_recall=recall,localization_error_1_minus_iou=error)
    pixels = [x["pixels"] for x in items if x["pixels"] is not None]
    if pixels:
        tp, fp, fn = np.sum(pixels, axis=0).tolist()
        result.update(segmentation_n=len(pixels), iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                      pixel_precision=tp/(tp+fp) if tp+fp else None, pixel_recall=tp/(tp+fn) if tp+fn else None)
    d=[x['dice'] for x in items if x['dice'] is not None]; result.update(segmentation_positive_n=len(d),dice=float(np.mean(d)) if d else None)
    result['region_accuracy']=float(np.mean([x['region_ok'] for x in items])) if items else None
    return result
@torch.no_grad()
def evaluate(model,loader,device,task="joint",threshold=.5,select_threshold=False,pos_weight=1.):
    model.eval(); items=[]; ls=[]
    from .model import REGIONS
    for x,ts in loader:
        o=model(x.to(device)); total,components=losses(o,ts,pos_weight,model.variant=='stride16'); ls.append(float(total if task=='joint' else components[task]))
        for i,t in enumerate(ts):
            dice=None; pixels=None; m=t['mask']
            if m is not None and t.get('mask_complete',True):
                p = o['seg'][i].cpu().sigmoid() >= .5
                valid = t.get("mask_valid", torch.ones_like(m, dtype=torch.bool))
                p, m = p[valid], m.bool()[valid]
                tp, fp, fn = int((p & m).sum()), int((p & ~m).sum()), int((~p & m).sum())
                pixels = [tp, fp, fn]
                if m.any():
                    dice = 2*tp/(2*tp+fp+fn)
            items.append(dict(label=t['label'],prob=float(o['cls'][i].sigmoid()),region=t['region'],age_group=t['age_group'],source=t['source'],region_ok=REGIONS[int(o['region'][i].argmax())]==t['region'],gt=None if t['boxes'] is None or not t.get('boxes_complete',True) else np.array(t['boxes']),det=list(zip(o['obj'][i].sigmoid().cpu().tolist(),o['boxes'][i].cpu().tolist())),dice=dice,pixels=pixels))
    if select_threshold:
        labeled=[(item['label'],item['prob']) for item in items if item['label'] is not None]
        if len({y for y,_ in labeled})==2:
            fpr,tpr,candidates=roc_curve(*zip(*labeled))
            valid=np.flatnonzero(np.isfinite(candidates)&(candidates>=0)&(candidates<=1))
            if valid.size:
                threshold=float(candidates[valid[np.argmax((tpr-fpr)[valid])]])
    groups={}
    for key in ['region','age_group','source']:
        groups[key]={v:summarize([r for r in items if r[key]==v],threshold) for v in sorted({r[key] for r in items})}
    return dict(overall=summarize(items,threshold),groups=groups,loss=float(np.mean(ls)),classification_threshold=threshold)
def main():
    p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--out',default='checkpoints'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch',type=int,default=8); p.add_argument('--size',type=int,default=512); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=42); p.add_argument('--cpu',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--pilot',action='store_true'); p.add_argument('--finalize',action='store_true'); p.add_argument('--variant',choices=['legacy','stride16'],default='legacy'); p.add_argument('--task',choices=['cls','det','seg','joint'],default='joint'); p.add_argument('--accumulate',type=int,default=1); p.add_argument('--init-checkpoint',type=Path); a=p.parse_args()
    if a.accumulate<1 or a.resume and a.init_checkpoint:
        p.error('Choose a positive accumulation factor and either initialize or resume')
    if a.size<64 or a.size%32: raise ValueError('size must be multiple of 32 >=64')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rows=read_manifest(a.manifest); report=audit(rows); out=Path(a.out); out.mkdir(parents=True,exist_ok=True);
    if (out/'evaluation.json').exists(): raise SystemExit('This run has already been evaluated. Its test results are frozen.')
    if (out/'last.pt').exists() and not a.resume: raise SystemExit('Existing run: use --resume or a new --out directory')
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    if report['errors'] or any(not report['counts'].get(s) for s in ['train','val','test']): raise SystemExit('Audit failed or split empty: see audit.json')
    for s in ['train','val','test']:
        if {r['label'] for r in rows if r['split']==s and r.get('label') is not None}!={0,1}: raise SystemExit(f'{s}: both fracture and normal class labels required')
    supervised={'det':'boxes','seg':'mask'}.get(a.task)
    if supervised and not all(any(r.get(supervised) for r in rows if r['split']==fold) for fold in ('train','val')):
        raise SystemExit(f'{a.task} needs reviewed {supervised} in train and validation')
    train_classes = [r["label"] for r in rows if r["split"] == "train"]
    pos_weight = train_classes.count(0)/train_classes.count(1)
    digest=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(); device=torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda');
    if device.type=='cpu' and not a.cpu: raise SystemExit('No GPU. Pass --cpu only for intentional CPU training.')
    loaders={s:DataLoader(Xrays([r for r in rows if r['split']==s],a.size,augment=s=='train'),batch_size=a.batch,shuffle=s=='train',num_workers=a.workers,collate_fn=collate,pin_memory=device.type=='cuda') for s in ['train','val','test']}
    m=FractureModel(pretrained=not (a.resume or a.init_checkpoint),variant=a.variant).to(device); opt=torch.optim.AdamW(m.parameters(),lr=1e-4); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); best=float('inf'); history=[]; start=0
    if a.init_checkpoint:
        m.load_state_dict(torch.load(a.init_checkpoint,map_location=device,weights_only=True)['model'])
    if a.resume:
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True); assert saved['manifest_sha256']==digest and saved['size']==a.size and saved.get('variant','legacy')==a.variant and saved.get('task','joint')==a.task and saved.get('accumulate',1)==a.accumulate,'resume mismatch'; m.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler']); best=saved['best']; history=saved['history']; start=saved['epoch']+1
    stale=saved.get('stale', 0) if a.resume else 0
    for epoch in range(start,a.epochs):
        if stale>=6:break
        m.train(); logs=[]
        opt.zero_grad(set_to_none=True)
        steps=len(loaders['train'])
        for i,(x,t) in enumerate(loaders['train']):
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                total,components=losses(m(x.to(device)),t,pos_weight,a.variant=='stride16')
                loss=total if a.task=='joint' else components[a.task]
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            window=min(a.accumulate,steps-i//a.accumulate*a.accumulate)
            scaler.scale(loss/window).backward()
            if (i+1)%a.accumulate==0 or i+1==steps:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            logs.append(float(loss.detach()))
        val=evaluate(m,loaders['val'],device,a.task,select_threshold=True,pos_weight=pos_weight); history.append({'epoch':epoch+1,'train_loss':float(np.mean(logs)),'val':val}); print(json.dumps(history[-1]),flush=True)
        improved=val['loss']<best
        if improved: best=val['loss']; stale=0; atomic_checkpoint({'model':m.state_dict(),'size':a.size,'manifest_sha256':digest,'epoch':epoch,'variant':a.variant},out/'best.pt')
        else: stale+=1
        atomic_checkpoint(dict(model=m.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),size=a.size,manifest_sha256=digest,epoch=epoch,best=best,history=history,stale=stale,variant=a.variant,task=a.task,accumulate=a.accumulate),out/'last.pt'); (out/'history.json').write_text(json.dumps(history,indent=2))
        if stale>=6:break
    if not a.finalize and not a.pilot:
        return
    evaluation_path = out / 'evaluation.json'
    if evaluation_path.exists():
        raise SystemExit('Held-out evaluation already recorded in this run directory')
    ck=torch.load(out/'best.pt',map_location=device,weights_only=True); m.load_state_dict(ck['model']); threshold=history[ck['epoch']]['val'].get('classification_threshold',.5); result=evaluate(m,loaders['test'],device,a.task,threshold=threshold,pos_weight=pos_weight); evaluation_path.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2));
    if a.pilot or a.task!='joint':
        return
    # research-demo capability flags are explicit engineering gates, not clinical clearance
    caps = {}
    val_best = history[ck['epoch']]['val']['groups']['region']
    classification_targets = {'accuracy': .90, 'sensitivity': .90, 'specificity': .85,
                              'f1': .85, 'auroc': .90}
    for region, test in result['groups']['region'].items():
        validation = val_best.get(region, {})
        cohorts = (test, validation)
        caps[region] = {
            'classification': all(q.get('classification_n', 0) >= 50 and
                                  all((q.get(k) or 0) >= v for k,v in classification_targets.items())
                                  for q in cohorts),
            'detection': all(q.get('detection_n', 0) >= 30 and (q.get('ap50') or 0) >= .75 for q in cohorts),
            'segmentation': all(q.get('segmentation_positive_n', 0) >= 20 and (q.get('dice') or 0) >= .75 for q in cohorts),
        }
    (out/'release.json').write_text(json.dumps({'research_only':True,'classification_threshold':threshold,'evaluation_sha256':hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),'capabilities':caps,'age_validation':'not approved for clinical use; check subgroup metrics'},indent=2))
if __name__=='__main__':main()
