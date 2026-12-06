"""Dense localization V2: longer training, box refinement, hard negatives, confidence fusion.
Development only, same 256/24 cohort. No holdout access or saved trained checkpoints."""
from pathlib import Path
p=Path(__file__).with_name('run_localization_pilot.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    sca=')].replace("'localization_pilot.tmp'","'dense_refinement.tmp'").replace("'localization_pilot.json'","'dense_refinement.json'")
exec(compile(prefix,str(p),'exec'))
report={'status':'running','scope':'same 256/24 selection cohort, positive radiographs only; no publisher val/test or reserved confirmation access; no patient independence claim','localization':{},'segmentation':{},'gate':{'coverage':.90,'iou50_recall':.35,'max_mean_crop_area':.40,'dice_gain':.05}}
save()
def gate(m):
    return m['mean_coverage']>=.90 and m['iou50_recall']>=.35 and m['mean_valid_area']<=.40
def context_rect(box,factor=1.6,rng=None):
    x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2;side=max(.12,min(.55,factor*max(x2-x1,y2-y1)))
    if rng:
        side=np.clip(side*rng.uniform(.85,1.20),.10,.60);cx+=rng.uniform(-.12,.12)*side;cy+=rng.uniform(-.12,.12)*side
    n=int(np.clip(round(side*N/2)*2,32,N));a=int(np.clip(round((cx*N-n/2)/2)*2,0,N-n));b=int(np.clip(round((cy*N-n/2)/2)*2,0,N-n))
    return a,b,a+n,b+n
def clipbox(b):
    a,b,c,d=np.clip(b,0,1);return [float(a),float(b),float(c),float(d)]
def jitter_box(box,rng):
    a,b,c,d=box;w=c-a;h=d-b;cx=(a+c)/2+rng.uniform(-.7,.7)*w;cy=(b+d)/2+rng.uniform(-.7,.7)*h
    w*=rng.uniform(.55,1.75);h*=rng.uniform(.55,1.75)
    return clipbox([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
def refine_input(row,box):
    a,b,c,d=context_rect(box,2.8);side=c-a
    img=cv2.resize(row[0][b:d,a:c],(160,160),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    # Explicit initial proposal geometry supplied as a second image channel.
    t=np.zeros((160,160),np.float32)
    x1,y1,x2,y2=np.clip(np.array([box[0]*N-a,box[1]*N-b,box[2]*N-a,box[3]*N-b])/side*160,0,160).astype(int)
    t[y1:y2,x1:x2]=1
    return np.stack([(img-.5)/.25,t]),(a,b,c,d)
class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(2,24,5,2,2),nn.GroupNorm(4,24),nn.GELU(),Block(24,32),nn.MaxPool2d(2),Block(32,48),nn.MaxPool2d(2),Block(48,64),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d((5,5)),nn.Flatten(),nn.Linear(1600,128),nn.GELU())
        self.box=nn.Linear(128,4);self.qual=nn.Linear(128,1)
    def forward(self,x):
        h=self.body(x);r=self.box(h).sigmoid();lo=torch.minimum(r[:,:2],r[:,2:]);hi=torch.maximum(r[:,:2],r[:,2:]);return torch.cat([lo,hi],1),self.qual(h)[:,0]
def build_refiner_data(rows,prs,sd):
    rng=random.Random(sd);samples=[];counts={'positive':0,'negative':0,'ambiguous':0}
    for row,pr in zip(rows,prs):
        boxes=row[3];cands=[b for b,_ in pr]
        for b in boxes:cands+=[jitter_box(b,rng) for _ in range(5)]
        for _ in range(3):
            w=rng.uniform(.04,.18);h=rng.uniform(.04,.18);x=rng.uniform(0,1-w);y=rng.uniform(0,1-h);cands.append([x,y,x+w,y+h])
        for b in cands:
            if b[2]<=b[0] or b[3]<=b[1]:continue
            g=max(boxes,key=lambda a:iou(a,b));over=iou(g,b)
            x,rect=refine_input(row,b);a,c0,c,d=rect;side=c-a
            target=np.array([g[0]*N-a,g[1]*N-c0,g[2]*N-a,g[3]*N-c0],np.float32)/side
            positive=over>=.10 and bool(np.all(target>=0) and np.all(target<=1))
            if not positive and over>.05:counts['ambiguous']+=1;continue
            counts['positive' if positive else 'negative']+=1
            samples.append((x,target.clip(0,1),float(positive)))
    assert counts['positive'] and counts['negative'];return samples,counts
@torch.no_grad()
def apply_refiner(net,rows,prs):
    net.eval();out=[]
    for row,pr in zip(rows,prs):
        if not pr:out.append([]);continue
        data=[refine_input(row,b) for b,_ in pr]
        x=torch.from_numpy(np.stack([a[0] for a in data])).cuda()
        with torch.autocast('cuda',dtype=torch.float16):bs,ql=net(x)
        q=ql.float().sigmoid().cpu().numpy();bs=bs.float().cpu().numpy();boxes=[];scores=[]
        for (old,sc),z,qual,(_,rc) in zip(pr,bs,q,data):
            a,b,c,d=rc;side=c-a;bb=clipbox([(a+z[0]*side)/N,(b+z[1]*side)/N,(a+z[2]*side)/N,(b+z[3]*side)/N])
            # Retain proposal geometry when refiner has low positive-match confidence.
            alpha=float(np.clip(2*(qual-.25),0,.85))
            bb=clipbox(np.array(old)*(1-alpha)+np.array(bb)*alpha)
            boxes.append(bb);scores.append(float(sc)*float(qual))
        out.append(filter_boxes(boxes,scores))
    return out
def fit_refiner(tr,va,sd=42):
    seed(sd);rng=random.Random(sd);samples,counts=build_refiner_data(tr_native,tr,sd)
    report['refinement_training']={'counts':counts,'examples':len(samples),'steps':512,'batch':16};save()
    net=Refiner().cuda();opt=torch.optim.AdamW(net.parameters(),lr=3e-4);sc=torch.amp.GradScaler('cuda');pos=[i for i,s in enumerate(samples) if s[2]];neg=[i for i,s in enumerate(samples) if not s[2]]
    hist=[]
    for step in range(1,513):
        idx=rng.choices(pos,k=8)+rng.choices(neg,k=8);rng.shuffle(idx);rows=[samples[i] for i in idx]
        x=torch.from_numpy(np.stack([r[0] for r in rows])).cuda();y=torch.from_numpy(np.stack([r[1] for r in rows])).cuda();v=torch.tensor([r[2] for r in rows],device='cuda')
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            b,q=net(x);l=F.binary_cross_entropy_with_logits(q.float(),v)+4*(F.smooth_l1_loss(b.float(),y,reduction='none')*v[:,None]).sum()/v.sum().clamp_min(1)
        assert torch.isfinite(l)
        sc.scale(l).backward();sc.step(opt);sc.update()
        if step%128==0:
            pr=apply_refiner(net,va_native,va);m=summarize(va_native,pr);m['step']=step;hist.append(m)
            report['localization']['refiner']={'history':hist,'final':m};save()
            print('REFINER',step,{k:v for k,v in m.items() if k!='details'},flush=True)
    res=(apply_refiner(net,tr_native,tr),apply_refiner(net,va_native,va))
    del net,opt,sc;gc.collect();torch.cuda.empty_cache();return res
def negative_pool(rows,prs):
    out=[];counts={'proposal_empty':0,'shifted_empty':0}
    rng=random.Random(923)
    for i,(row,pr) in enumerate(zip(rows,prs)):
        for box,_ in pr:
            rc=context_rect(box,1.6)
            a,b,c,d=rc
            if not row[1][b:d,a:c].any() and row[2][b:d,a:c].mean()>=.5:
                out.append((i,rc));counts['proposal_empty']+=1
        for box,_ in pr:
            a,b,c,d=box;w=c-a;h=d-b
            for _ in range(6):
                dx=rng.choice([-1,1])*rng.uniform(.8,3)*max(w,.03);dy=rng.choice([-1,1])*rng.uniform(.8,3)*max(h,.03)
                shifted=clipbox([a+dx,b+dy,c+dx,d+dy])
                if shifted[2]<=shifted[0] or shifted[3]<=shifted[1]:continue
                rc=context_rect(shifted,1.6);x0,y0,x1,y1=rc
                if not row[1][y0:y1,x0:x1].any() and row[2][y0:y1,x0:x1].mean()>=.5:
                    out.append((i,rc));counts['shifted_empty']+=1;break
    assert out
    report['negative_mining']=counts;save();return out
@torch.no_grad()
def regional_maps(net,pr,factor=1.6):
    net.eval();ps=[];seen=[];qualities=[]
    for row,boxes in zip(va_native,pr):
        dst=np.zeros((512,512),np.float32);cover=np.zeros_like(dst,dtype=bool);qual=np.zeros_like(dst)
        for box,conf in boxes:
            a,b,c,d=context_rect(box,factor);x,_,_=unpack(transform_item(row,(a,b,c,d)))
            with torch.autocast('cuda',dtype=torch.float16):z=net(x[None].cuda())[0].float().sigmoid()[0].cpu().numpy()
            a,b,c,d=a//2,b//2,c//2,d//2;q=cv2.resize(z,(c-a,d-b),interpolation=cv2.INTER_LINEAR)
            # Confidence is a heuristic, not a calibrated clinical probability.
            confidence=float(np.clip(conf,0,1));take=q>dst[b:d,a:c]
            qual[b:d,a:c]=np.where(take,confidence,qual[b:d,a:c]);dst[b:d,a:c]=np.maximum(dst[b:d,a:c],q);cover[b:d,a:c]=True
        ps.append(dst);seen.append(cover);qualities.append(qual)
    return ps,seen,qualities
def evaluate_regions(net,pr,glob):
    local,seen,quality=regional_maps(net,pr)
    oracle,_,_=regional_maps(net,[[(b,1.) for b in row[3]] for row in va_native])
    recipes={'fixed35':[],'confidence_aware':[],'confidence_agreement':[]}
    for p,m,q,g in zip(local,seen,quality,glob):
        recipes['fixed35'].append(np.where(m,.35*p+.65*g,g))
        # Entropy proxy and relative global confidence, with bounded regional influence.
        certainty=np.abs(2*p-1);uncertain=1-np.abs(2*g-1)
        w=np.clip(.10+.50*q*certainty*uncertain,.10,.60)
        recipes['confidence_aware'].append(np.where(m,w*p+(1-w)*g,g))
        agree=1-np.abs(p-g);w2=np.clip(.10+.55*q*certainty*uncertain*agree,.10,.65)
        recipes['confidence_agreement'].append(np.where(m,w2*p+(1-w2)*g,g))
    return {'roi_only':score(local),'oracle':score(oracle),'fusion':{k:score(v) for k,v in recipes.items()}}
def roi_train(name,trp,vap,glob,pool,hard,sd=42):
    seed(sd);rng=random.Random(sd);nrng=random.Random(sd+1000);net=Net().cuda()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;nneg=0
    for step in range(1,769):
        if pos>=len(order):order=list(range(len(tr_native)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2;items=[]
        for i in ix:
            row=tr_native[i];pr=trp[i]
            box=rng.choice(pr)[0] if pr and rng.random()<.25 else rng.choice(row[3])
            items.append(transform_item(row,context_rect(box,2.2,rng)))
        if hard and step%2==0:
            i,rc=nrng.choice(pool);items[1]=transform_item(tr_native[i],rc);assert not items[1][1].any();nneg+=1
        x,y,v=batch(items,[0,1])
        if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            p,l=net(x)
            if hard:
                posmask=y.flatten(1).sum(1)>0;negative=~posmask;loss=p.float().sum()*0
                if posmask.any():loss=loss+objective(p[posmask],y[posmask],v[posmask],None if l is None else l[posmask],'old')*posmask.float().mean()
                if negative.any():
                    nlog=p[negative].float();valid=v[negative];nb=F.softplus(nlog)*valid
                    loss=loss+.75*nb.sum()/valid.sum().clamp_min(1)*negative.float().mean()
                    if l is not None:loss=loss+.15*F.softplus(l[negative].float()).mean()*negative.float().mean()
            else:loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
        if step%256==0:
            rec=evaluate_regions(net,vap,glob);rec.update(step=step,explicit_negatives=nneg);hist.append(rec)
            report['segmentation'][name]={'history':hist,'final':rec};save()
            print('SEG',name,step,'roi',rec['roi_only']['dice'],'oracle',rec['oracle']['dice'],'fusion',{k:v['dice'] for k,v in rec['fusion'].items()},flush=True)
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
try:
    sca=json.loads((ROOT/'equal_epoch_metrics.json').read_text());gen=json.loads((ROOT/'generalization_metrics.json').read_text());ens=json.loads((D/'teacher_ensemble.json').read_text())
    prev=json.loads((D/'dense_roi_retry.json').read_text())
    ids=sca['split']['train_nested']['256'];dev_ids=gen['split']['selection_dev'];reserve=set(gen['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert ids==prev['split']['train'] and dev_ids==prev['split']['dev'] and not set(ids)&(set(dev_ids)|reserve)
    report['split']={'train':ids,'dev':dev_ids,'excluded_confirmation_count':len(reserve)}
    report['budget']={'detector_updates':1536,'refiner_updates':512,'full_updates':768,'roi_updates_each':768,'roi_training_batch':2,'hard_negative_fraction':.25,'seed':42}
    report['policy']={'detector_gate_first':True,'crop_factor':1.6,'fusion_candidates':['fixed35','confidence_aware','confidence_agreement'],'refiner_quality':'positive-match confidence heuristic','hard_negatives':'verified empty crops from positive radiographs, not fracture-negative patients','comparison':'final fixed step; one seed only'};save()
    tr_native=stage_native(ids);va_native=stage_native(dev_ids);tr_full=[transform_item(r) for r in tr_native];va_full=[transform_item(r) for r in va_native]
    report['staging']={'train':len(tr_native),'dev':len(va_native)};save()
    rawtr,rawva=fit_detector('dense',42,1536)
    # Refine regardless of long-run gate, then use the qualifying variant if any.
    rtr,rva=fit_refiner(rawtr,rawva)
    metrics={k:report['localization'][k]['final'] for k in ['dense','refiner']}
    eligible=[k for k,m in metrics.items() if gate(m)]
    winner=max(eligible or list(metrics),key=lambda k:(metrics[k]['iou50_recall'],metrics[k]['mean_coverage'],-metrics[k]['mean_valid_area']))
    report['selected_detector']=winner;report['localization_passed']=bool(eligible);save()
    trp,vap=(rtr,rva) if winner=='refiner' else (rawtr,rawva)
    pool=negative_pool(tr_native,trp)
    glob=fit_segment('full',768,trp,vap)
    # Matched ROI baseline and hard-negative ablation, both with identical final-step evaluation recipes.
    roi_train('roi_standard',trp,vap,glob,pool,False)
    roi_train('roi_hard_negative',trp,vap,glob,pool,True)
    b=report['segmentation']['full']['final']['full']['dice']
    candidates=[(v['dice'],n,k) for n in ['roi_standard','roi_hard_negative'] for k,v in report['segmentation'][n]['final']['fusion'].items()]
    q,n,k=max(candidates)
    report['comparison']={'full_dice':b,'previous_fused_dice':prev['comparison']['fused_dice'],'winner':n,'fusion':k,'fused_dice':q,'gain':q-b,'passed':bool(eligible and q-b>=.05),'repeat_required':True}
    report['status']='completed';report['decision']='repeat on second seed and untouched confirmation before Kaggle' if report['comparison']['passed'] else 'no qualified segmentation candidate; preserve results';save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
