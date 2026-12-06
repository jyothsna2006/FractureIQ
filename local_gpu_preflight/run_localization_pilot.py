"""Matched localization-first experiment, native-canvas ROI inference. No saved checkpoints."""
from pathlib import Path
p=Path(__file__).with_name('run_teacher_student.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    scaling=')].replace("'teacher_student.tmp'","'localization_pilot.tmp'").replace("'teacher_student.json'","'localization_pilot.json'")
exec(compile(prefix,str(p),'exec'))
import cv2,math
N=1024
report={'status':'running','scope':'local 256/24 selection development only; both confirmation sets and publisher validation/test excluded; mask-derived boxes; no clinical claim','localization':{},'segmentation':{},'gate':{'coverage':.90,'iou50_recall':.35,'max_mean_crop_area':.40,'dice_gain':.05}}
save()
def save():
    q=D/'localization_pilot.tmp';q.write_text(json.dumps(report,indent=2));q.replace(D/'localization_pilot.json')
def native_pack(im,mask):
    w,h=im.size;scale=min(N/w,N/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(N-nw)//2,(N-nh)//2
    x=Image.new('L',(N,N));x.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
    m=Image.new('L',(N,N));m.paste(mask.resize((nw,nh),Image.Resampling.NEAREST),(a,b))
    y=(np.asarray(m)>0).astype(np.uint8);v=np.zeros_like(y);v[b:b+nh,a:a+nw]=1
    k,labels,stats,centers=cv2.connectedComponentsWithStats(y,8)
    boxes=[]
    for x0,y0,w0,h0,area in stats[1:]:
        if area>=1:boxes.append([x0/N,y0/N,(x0+w0)/N,(y0+h0)/N])
    assert boxes
    return np.asarray(x).copy(),y,v,boxes
def stage_native(ids):
    out=[]
    for j in range(0,len(ids),8):
        out.extend([native_pack(im,m) for _,im,m in native_images(ids[j:j+8])])
    return out
def transform_item(row,rect=None):
    a,b,c,d=rect or (0,0,N,N)
    x,y,v=row[:3]
    x=cv2.resize(x[b:d,a:c],(512,512),interpolation=cv2.INTER_LINEAR)
    y=cv2.resize(y[b:d,a:c],(512,512),interpolation=cv2.INTER_NEAREST)
    v=cv2.resize(v[b:d,a:c],(512,512),interpolation=cv2.INTER_NEAREST)
    return x,y,v
def iou(a,b):
    t=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return t/max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-t)
def filter_boxes(boxes,scores):
    keep=[]
    for j in np.argsort(-np.asarray(scores)):
        a=np.clip(boxes[j],0,1).tolist()
        if a[2]-a[0]<.005 or a[3]-a[1]<.005:continue
        if any(iou(a,b[0])>.4 for b in keep):continue
        keep.append((a,float(scores[j])))
        if len(keep)==3:break
    return keep
def crop_rect(box,rng=None):
    x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2
    side=max(.12,min(.55,2.2*max(x2-x1,y2-y1)))
    if rng:
        side=np.clip(side*rng.uniform(.85,1.20),.10,.60);cx+=rng.uniform(-.12,.12)*side;cy+=rng.uniform(-.12,.12)*side
    n=int(np.clip(round(side*N/2)*2,32,N));a=int(np.clip(round((cx*N-n/2)/2)*2,0,N-n));b=int(np.clip(round((cy*N-n/2)/2)*2,0,N-n))
    return a,b,a+n,b+n
def summarize(rows,preds):
    hits25=hits50=total=0;cov=[];areas=[];full=[];details=[]
    for row,pr in zip(rows,preds):
        x,y,v,boxes=row;cover=np.zeros_like(y,dtype=bool)
        for box,score in pr:
            a,b,c,d=crop_rect(box);cover[b:d,a:c]=1
        q=float((cover&y.astype(bool)).sum()/max(1,y.sum()));area=float((cover&v.astype(bool)).sum()/max(1,v.sum()))
        ov=[max([iou(t,b[0]) for b in pr],default=0.) for t in boxes]
        total+=len(ov);hits25+=sum(z>=.25 for z in ov);hits50+=sum(z>=.5 for z in ov);cov.append(q);areas.append(area);full.append(q>=.95)
        details.append({'coverage':q,'area':area,'iou':ov,'proposals':pr})
    return {'iou25_recall':hits25/max(1,total),'iou50_recall':hits50/max(1,total),'mean_coverage':float(np.mean(cov)),'coverage_ge95':float(np.mean(full)),'mean_valid_area':float(np.mean(areas)),'n_images':len(rows),'n_boxes':total,'details':details}
class Dense(nn.Module):
    def __init__(self):
        super().__init__();base=FractureModel(pretrained=False);base.load_state_dict(wrist['model']);self.encoder=base.encoder
        self.proj=nn.ModuleList([nn.Conv2d(c,24,1) for c in [32,64,160,256]])
        self.fuse=Block(96,32);self.center=nn.Conv2d(32,1,1);self.shape=nn.Conv2d(32,4,1)
        nn.init.constant_(self.center.bias,-3.0)
    def forward(self,x):
        fs=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        z=self.fuse(torch.cat([up(p(f),fs[0]) for p,f in zip(self.proj,fs)],1))
        return self.center(z)[:,0],self.shape(z).float()
def dense_target(boxes,valid,side,device):
    heat=np.zeros((len(boxes),side,side),np.float32); reg=np.zeros((len(boxes),4,side,side),np.float32);pos=np.zeros_like(heat)
    for k,bb in enumerate(boxes):
        for a,b,c,d in bb:
            cx=(a+c)*side/2;cy=(b+d)*side/2;ix=min(side-1,max(0,int(cx)));iy=min(side-1,max(0,int(cy)))
            w=(c-a)*side;h=(d-b)*side;sig=max(1.,min(4.,min(w,h)/3))
            r=int(math.ceil(3*sig));x0=max(0,ix-r);x1=min(side,ix+r+1);y0=max(0,iy-r);y1=min(side,iy+r+1)
            yy,xx=np.mgrid[y0:y1,x0:x1];heat[k,y0:y1,x0:x1]=np.maximum(heat[k,y0:y1,x0:x1],np.exp(-((xx-ix)**2+(yy-iy)**2)/(2*sig*sig)))
            pos[k,iy,ix]=1;reg[k,:,iy,ix]=[cx-ix,cy-iy,math.log(max(w,1e-3)),math.log(max(h,1e-3))]
    return tuple(torch.from_numpy(q).to(device) for q in (heat,reg,pos))
def dense_loss(pred,boxes,v):
    l,s=pred;l=l.float();n=l.shape[-1];t,r,pos=dense_target(boxes,v,n,l.device)
    valid=F.adaptive_max_pool2d(v[:,None],(n,n))[:,0]>.5
    prob=l.sigmoid();b=F.binary_cross_entropy_with_logits(l,pos,reduction='none')
    loss=((b*(1-prob)**2*pos)+(b*prob**2*(1-t)**4*(1-pos)*valid)).sum()/pos.sum().clamp_min(1)
    rr=F.smooth_l1_loss(s,r,reduction='none');return loss+1.5*(rr*pos[:,None]).sum()/pos.sum().clamp_min(1)
@torch.no_grad()
def proposals(model,data,kind):
    model.eval();out=[]
    for row in data:
        x,y,v=unpack(row);x=x[None].cuda()
        with torch.autocast('cuda',dtype=torch.float16):z=model(x)
        if kind=='legacy':
            boxes=z['boxes'][0].float().cpu().numpy();scores=z['obj'][0].float().sigmoid().cpu().numpy()
        else:
            l,s=z;prob=l[0].float().sigmoid();n=prob.shape[-1]
            peak=(prob==F.max_pool2d(prob[None,None],3,1,1)[0,0]);q=(prob*peak).reshape(-1);val,ix=q.topk(40)
            scores=val.cpu().numpy();s=s[0].detach().cpu().numpy();boxes=[]
            for j in ix.cpu().tolist():
                y0,x0=divmod(j,n);dx,dy,lw,lh=s[:,y0,x0]
                cx=(x0+float(np.clip(dx,0,1)))/n;cy=(y0+float(np.clip(dy,0,1)))/n
                w=float(np.exp(np.clip(lw,-4,math.log(n))))/n;h=float(np.exp(np.clip(lh,-4,math.log(n))))/n
                boxes.append([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
        out.append(filter_boxes(boxes,scores))
    return out
def fit_detector(kind,seedn,steps):
    seed(seedn);rng=random.Random(seedn)
    if kind=='legacy':
        net=FractureModel(pretrained=False,variant='legacy')
        ck=loadzip('fractureiq-checkpoints.zip','det/best.pt');net.load_state_dict(ck['model'])
    else:net=Dense()
    net.cuda();torch.cuda.reset_peak_memory_stats()
    if kind=='legacy':
        report['localization']['frozen_wrist']=summarize(va_native,proposals(net,va_full,kind));save()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':3e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4 if kind=='dense' else 3e-5}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0
    for step in range(1,steps+1):
        if pos>=len(order):order=list(range(len(tr_full)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2
        x,y,v=batch(tr_full,ix);boxes=[[list(z) for z in tr_native[i][3]] for i in ix]
        if rng.random()<.5:x=x.flip(-1);v=v.flip(-1);boxes=[[[1-c,b,1-a,d] for a,b,c,d in bb] for bb in boxes]
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            pred=net(x)
            if kind=='legacy':
                targets=[dict(label=None,region=None,mask=None,boxes=b,boxes_complete=True) for b in boxes]
                loss=namespace['losses'](pred,targets,1.,False)[1]['det']
            else:loss=dense_loss(pred,boxes,v)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.);scaler.step(opt);scaler.update()
        if step%256==0:
            pr=proposals(net,va_full,kind);rec=summarize(va_native,pr);rec['step']=step;rec['peak_mib']=torch.cuda.max_memory_allocated()/2**20;hist.append(rec)
            report['localization'][kind]={'history':hist,'final':rec};save()
            print(kind,step,{k:v for k,v in rec.items() if k!='details'},flush=True)
    tr=proposals(net,tr_full,kind);va=proposals(net,va_full,kind)
    del net,opt,scaler;gc.collect();torch.cuda.empty_cache()
    return tr,va
def fit_segment(mode,steps,tr_proposals,va_proposals):
    seed(42);rng=random.Random(42);net=Net().cuda();opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;torch.cuda.reset_peak_memory_stats()
    for step in range(1,steps+1):
        if pos>=len(order):order=list(range(len(tr_native)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2;items=[]
        for i in ix:
            if mode=='full':items.append(tr_full[i]);continue
            row=tr_native[i];boxes=tr_proposals[i]
            if boxes and rng.random()<.25:box=rng.choice(boxes)[0]
            else:box=rng.choice(row[3])
            items.append(transform_item(row,crop_rect(box,rng)))
        x,y,v=batch(items,list(range(len(items))))
        if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
        if step%256==0:
            if mode=='full':
                preds=full_prob(net);rec={'full':score(preds)}
            else:
                local,seen=roi_prob(net,va_proposals);ora,_=roi_prob(net,[[(b,1.) for b in row[3]] for row in va_native])
                fused=[np.where(m,.65*p+.35*q,q) for p,m,q in zip(local,seen,global_probs)]
                rec={'roi_only':score(local),'oracle_roi':score(ora),'fused':score(fused)}
            rec.update(step=step,peak_mib=torch.cuda.max_memory_allocated()/2**20);hist.append(rec);report['segmentation'][mode]={'history':hist,'final':rec};save()
            print('SEG',mode,step,{k:v.get('dice') if isinstance(v,dict) else v for k,v in rec.items()},flush=True)
    ret=full_prob(net) if mode=='full' else None
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
    return ret
@torch.no_grad()
def full_prob(net):
    net.eval();out=[]
    for r in va_full:
        x,y,v=unpack(r)
        with torch.autocast('cuda',dtype=torch.float16):p=net(x[None].cuda())[0].float().sigmoid()[0]
        out.append(p.cpu().numpy())
    return out
@torch.no_grad()
def roi_prob(net,pred):
    net.eval();out=[];seen=[]
    for row,pr in zip(va_native,pred):
        dst=np.zeros((512,512),np.float32);cover=np.zeros_like(dst,dtype=bool)
        for box,_ in pr:
            a,b,c,d=crop_rect(box);x,y,v=unpack(transform_item(row,(a,b,c,d)))
            with torch.autocast('cuda',dtype=torch.float16):p=net(x[None].cuda())[0].float().sigmoid()[0].cpu().numpy()
            a,b,c,d=a//2,b//2,c//2,d//2
            q=cv2.resize(p,(c-a,d-b),interpolation=cv2.INTER_LINEAR);dst[b:d,a:c]=np.maximum(dst[b:d,a:c],q);cover[b:d,a:c]=1
        out.append(dst);seen.append(cover)
    return out,seen
def score(ps):
    ds=[];pre=[];rec=[]
    for p,(_,y,v) in zip(ps,va_full):
        a=(p>=.5)&v.astype(bool);b=y.astype(bool)&v.astype(bool);tp=int((a&b).sum())
        ds.append(float(2*tp/max(1,a.sum()+b.sum())));pre.append(float(tp/max(1,a.sum())));rec.append(float(tp/max(1,b.sum())))
    return {'dice':float(np.mean(ds)),'precision':float(np.mean(pre)),'recall':float(np.mean(rec)),'per_image_dice':ds}
try:
    sca=json.loads((ROOT/'equal_epoch_metrics.json').read_text());gen=json.loads((ROOT/'generalization_metrics.json').read_text());ens=json.loads((D/'teacher_ensemble.json').read_text())
    ids=sca['split']['train_nested']['256'];dev_ids=gen['split']['selection_dev'];reserve=set(gen['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert len(ids)==256 and len(dev_ids)==24 and not set(ids)&(set(dev_ids)|reserve)
    report['split']={'train':ids,'dev':dev_ids,'excluded_confirmation_count':len(reserve)};report['budget']={'detector_updates':768,'segmentation_updates':768,'batch':2,'native_canvas':N,'input':512,'top_k':3};save()
    tr_native=stage_native(ids);va_native=stage_native(dev_ids);tr_full=[transform_item(r) for r in tr_native];va_full=[transform_item(r) for r in va_native]
    report['staging']={'train':len(tr_native),'dev':len(va_native),'native_boxes_train':sum(len(r[3]) for r in tr_native),'native_boxes_dev':sum(len(r[3]) for r in va_native)};save()
    predicted={}
    for k in ['legacy','dense']:
        try:predicted[k]=fit_detector(k,42,768)
        except Exception as e:
            report.setdefault('errors',{})[k]=repr(e);save();print('DETECTOR FAILED',k,repr(e),flush=True);gc.collect();torch.cuda.empty_cache()
    assert predicted,'no detector completed'
    # Fixed selection score penalizes oversized crop unions, then coverage, then tight box recall.
    def rank(k):
        m=report['localization'][k]['final'];return (m['mean_valid_area']<=.40,m['mean_coverage']-.5*max(0,m['mean_valid_area']-.40),m['iou50_recall'])
    winner=max(predicted,key=rank);m=report['localization'][winner]['final']
    report['selected_detector']=winner;report['localization_gate_passed']=bool(m['mean_coverage']>=.90 and m['iou50_recall']>=.35 and m['mean_valid_area']<=.40);save()
    trp,vap=predicted[winner];global_probs=fit_segment('full',768,trp,vap);fit_segment('roi',768,trp,vap)
    b=report['segmentation']['full']['final']['full']['dice'];r=report['segmentation']['roi']['final']
    report['comparison']={'full_dice':b,'predicted_roi_dice':r['roi_only']['dice'],'oracle_roi_dice':r['oracle_roi']['dice'],'fused_dice':r['fused']['dice'],'gain':r['fused']['dice']-b,'passed':bool(report['localization_gate_passed'] and r['fused']['dice']-b>=.05)}
    report['status']='completed';report['decision']='repeat and confirm before Kaggle' if report['comparison']['passed'] else 'no qualified ROI candidate yet';save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
