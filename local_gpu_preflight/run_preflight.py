"""Local RTX preflight: development-only subsets, no holdout access, no saved weights."""
import ast,csv,gc,hashlib,json,math,os,random,sys,time,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score,confusion_matrix
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
assert torch.cuda.is_available(), 'CUDA required; no CPU fallback'
torch.manual_seed(42); random.seed(42); np.random.seed(42)
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
device=torch.device('cuda')
print('CUDA',torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
# Restore the exact shared model implementation from the original notebook.
src=json.loads((PROJECT/'kaggle_wrist/FractureIQ_GPU_Readiness.ipynb').read_text(encoding='utf-8'))
bundled=ast.literal_eval(ast.parse(''.join(src['cells'][2]['source'])).body[0].value)
namespace={}; exec(compile(bundled['fractureiq/model.py'],'original_model','exec'),namespace)
FractureModel=namespace['FractureModel']
def loadzip(pattern,member):
    paths=list(PROJECT.rglob(pattern)); assert len(paths)==1,paths
    with zipfile.ZipFile(paths[0]) as z:
        import io
        raw=z.read(member)
        print('source checkpoint',pattern,member,hashlib.sha256(raw).hexdigest(),flush=True)
        return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
segck=loadzip('segmentation-development-checkpoints.zip','best.pt')
wrist=loadzip('fractureiq-checkpoints.zip','joint/last.pt')
assert segck['epoch']==16 and wrist['epoch']==7
SIZE=256
def read_image(p,mask=None):
    with Image.open(p) as im:
        im=im.convert('L'); w,h=im.size
        scale=min(SIZE/w,SIZE/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale)); a,b=(SIZE-nw)//2,(SIZE-nh)//2
        can=Image.new('L',(SIZE,SIZE)); can.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(a,b))
    x=torch.from_numpy(np.asarray(can,dtype=np.float32)/255).repeat(3,1,1)
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    if mask is None:return x
    with Image.open(mask) as m:
        can=Image.new('L',(SIZE,SIZE)); can.paste(m.convert('L').resize((nw,nh),Image.Resampling.NEAREST),(a,b))
    y=torch.from_numpy((np.asarray(can)>0).astype(np.float32)); v=torch.zeros_like(y); v[b:b+nh,a:a+nw]=1
    assert y.sum()>0
    return x,y,v
def split_subset(rows,base,ntr,nv,key):
    # Only publisher training/development training records. Group near duplicates before splitting.
    rows=sorted(rows,key=lambda r:hashlib.sha256(str(r[key]).encode()).hexdigest())
    dh=[]
    for r in rows:
        with Image.open(base/r['image']) as im: ar=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
        dh.append(sum(int(v)<<i for i,v in enumerate((ar[:,1:]>ar[:,:-1]).ravel())))
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,a in enumerate(dh):
        for j,b in enumerate(dh[:i]):
            if (a^b).bit_count()<=2: parent[find(i)]=find(j)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[find(i)].append(r)
    # Select groups with no cross-group near duplicates by construction.
    train=[]; val=[]
    for g in groups.values():
        if len(train)<ntr and len(train)+len(g)<=ntr: train+=g
        elif len(val)<nv and len(val)+len(g)<=nv: val+=g
        if len(train)==ntr and len(val)==nv:break
    assert len(train)==ntr and len(val)==nv,(len(train),len(val))
    return train,val
def up(x,ref): return F.interpolate(x,size=ref.shape[-2:],mode='bilinear',align_corners=False)
class Block(nn.Sequential):
    def __init__(self,a,b):super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.GELU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.GELU())
class Legacy(nn.Module):
    def __init__(self,base):
        super().__init__(); import copy
        self.p=copy.deepcopy(base.proj); self.s=copy.deepcopy(base.seg)
    def forward(self,h,x):
        z=[up(p(f.permute(0,2,3,1)).permute(0,3,1,2),h[0]) for p,f in zip(self.p,h)]
        return up(self.s(torch.cat(z,1)),x)[:,0],None
class New(nn.Module):
    def __init__(self,detail=False,dense=False):
        super().__init__(); self.detail=detail;self.dense=dense
        self.p=nn.ModuleList([nn.Conv2d(c,24,1) for c in [32,64,160,256]])
        self.d16=Block(48,24);self.d8=Block(48,24);self.d4=Block(48,24)
        if dense: self.loc=nn.Conv2d(24,1,1)
        if detail:
            self.raw=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.GELU());self.d2=Block(36,16);self.fin=nn.Sequential(nn.Conv2d(19,16,3,padding=1),nn.GELU(),nn.Conv2d(16,1,1))
        else: self.fin=nn.Conv2d(24,1,1)
    def forward(self,h,x):
        p=[m(f) for m,f in zip(self.p,h)];d=self.d16(torch.cat([up(p[3],p[2]),p[2]],1));d=self.d8(torch.cat([up(d,p[1]),p[1]],1));d=self.d4(torch.cat([up(d,p[0]),p[0]],1))
        l=self.loc(d)[:,0] if self.dense else None
        if l is not None: d=d*(.5+l.sigmoid()[:,None])
        if self.detail:
            r=self.raw(x);d=self.d2(torch.cat([up(d,r),r],1));o=self.fin(torch.cat([up(d,x),x],1))[:,0]
        else:o=up(self.fin(d),x)[:,0]
        return o,l
def loss_fn(p,y,v,loc=None,boundary=False):
    p=p.float(); pr=p.sigmoid(); dims=(1,2)
    bce=F.binary_cross_entropy_with_logits(p,y,reduction='none')
    pos=y*v;neg=(1-y)*v
    foc=bce*(1-torch.where(y>0,pr,1-pr))**2
    bal=.5*(foc*pos).sum(dims)/pos.sum(dims).clamp_min(1)+.5*(foc*neg).sum(dims)/neg.sum(dims).clamp_min(1)
    inter=(pr*y*v).sum(dims);fp=(pr*neg).sum(dims);fn=((1-pr)*pos).sum(dims)
    val=(bal+1-(inter+1)/(inter+.45*fp+.55*fn+1)).mean()
    if boundary:
        pg=F.max_pool2d(pr[:,None],3,1,1)+F.max_pool2d(-pr[:,None],3,1,1)
        yg=F.max_pool2d(y[:,None],3,1,1)+F.max_pool2d(-y[:,None],3,1,1)
        val=val+.2*((pg[:,0]-yg[:,0]).abs()*v).sum()/v.sum().clamp_min(1)
    if loc is not None:
        target=F.adaptive_max_pool2d(y[:,None],loc.shape[-2:])[:,0]; vv=F.adaptive_avg_pool2d(v[:,None],loc.shape[-2:])[:,0]>.5
        ll=F.binary_cross_entropy_with_logits(loc.float(),target,reduction='none')
        pp=target*vv;nnn=(1-target)*vv
        val=val+.3*((ll*pp).sum()/pp.sum().clamp_min(1)+(ll*nnn).sum()/nnn.sum().clamp_min(1))
    return val
def dice(p,y,v):
    p=(p.sigmoid()>=.5)&v.bool();y=y.bool()&v.bool()
    return (2*(p&y).sum((1,2))/(p.sum((1,2))+y.sum((1,2))).clamp_min(1)).detach().cpu().tolist()
def extract(base,rows,folder,seg):
    result=[]
    base.eval()
    with torch.no_grad():
        for r in rows:
            t=read_image(folder/r['image'],folder/r['mask'] if seg else None)
            x=t[0] if seg else t
            with torch.autocast('cuda',dtype=torch.float16):
                hs=base.encoder(pixel_values=x[None].cuda(),output_hidden_states=True).hidden_states
            # Cache in CPU RAM, no temporary feature files or checkpoints.
            result.append((x,[h[0].float().cpu() for h in hs],*(t[1:] if seg else [float(r['label'])])))
    return result
def batch(items,indices,seg=True):
    q=[items[i] for i in indices]
    x=torch.stack([z[0] for z in q]).cuda(); h=[torch.stack([z[1][j] for z in q]).cuda() for j in range(4)]
    if seg:return x,h,torch.stack([z[2] for z in q]).cuda(),torch.stack([z[3] for z in q]).cuda()
    return x,h,torch.tensor([z[2] for z in q],device='cuda')
def groups(n,bs=2,shuffle=False,seed=0):
    q=list(range(n))
    if shuffle:random.Random(seed).shuffle(q)
    return [q[i:i+bs] for i in range(0,n,bs)]
report={'scope':'local development preflight, not independent validation','device':torch.cuda.get_device_name(0),'resolution':SIZE,'segmentation':{},'elbow':{}}
def save():
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
def eval_seg(net,items):
    net.eval(); ds=[];loc_hits=[]
    with torch.no_grad():
        for q in groups(len(items)):
            x,h,y,v=batch(items,q)
            with torch.autocast('cuda',dtype=torch.float16):p,l=net(h,x)
            ds+=dice(p.float(),y,v)
            if l is not None:
                for a,b in zip(l,y):
                    ix=int(a.flatten().argmax()); yy=ix//a.shape[1];xx=ix%a.shape[1]
                    target=F.adaptive_max_pool2d(b[None,None],a.shape)[0,0];loc_hits.append(float(target[yy,xx]))
    return {'dice':float(np.mean(ds)),'top1_dense_hit':float(np.mean(loc_hits)) if loc_hits else None}
def seg():
    folder=PROJECT/'fracatlas_audit/seg_cohort'
    rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()]; rows=[r for r in rows if r['split']=='train']
    tr,va=split_subset(rows,folder,64,24,'source_image')
    report['segmentation_split']={'train':[r['source_image'] for r in tr],'inner_dev':[r['source_image'] for r in va]}
    base=FractureModel(pretrained=False);base.load_state_dict(segck['model']);base.cuda()
    print('Segmentation caching 64 train + 24 inner development images',flush=True)
    train=extract(base,tr,folder,True);valid=extract(base,va,folder,True)
    # Real encoder+decoder forward/backward sanity check, then discard modified parameters.
    smoke=New(True,True).cuda();base.encoder.train();x,h,y,v=batch(train,[0])
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda',dtype=torch.float16):
        hs=base.encoder(pixel_values=x,output_hidden_states=True).hidden_states;p,l=smoke(hs,x); loss=loss_fn(p,y,v,l,True)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in base.encoder.parameters())
    report['cuda_smoke']={'loss':float(loss.detach()),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    print('End-to-end GPU forward/backward',report['cuda_smoke'],flush=True)
    del smoke,hs,p,l,loss; base.zero_grad(set_to_none=True);torch.cuda.empty_cache();save()
    ref=Legacy(base).cuda(); report['segmentation']['frozen_v2']=eval_seg(ref,valid); print('frozen V2',report['segmentation']['frozen_v2'],flush=True);del ref
    # identical training budgets, same inner dev set; no checkpoint writes.
    for name,detail,dense,bound in [('baseline',False,False,False),('V5-A_dense',False,True,False),('V5-B_detail',True,False,False),('V5-C_boundary',True,False,True),('V5-D_combined',True,True,True)]:
        torch.manual_seed(42)
        model=(Legacy(base) if name=='baseline' else New(detail,dense)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=5e-4);sc=torch.amp.GradScaler('cuda')
        def step(items,idx):
            x,h,y,v=batch(items,idx);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=model(h,x);loss=loss_fn(p,y,v,l,bound)
            assert torch.isfinite(loss)
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);sc.step(opt);sc.update()
        # identical 8-image learning check. Do not use these warmed weights for comparison.
        model.train();initial=eval_seg(model,train[:8])['dice'];model.train()
        for k in range(24):step(train[:8],[2*(k%4),2*(k%4)+1])
        overfit=eval_seg(model,train[:8])['dice']
        print(name,'8-image learning check',initial,overfit,flush=True)
        del model,opt,sc;torch.manual_seed(42)
        model=(Legacy(base) if name=='baseline' else New(detail,dense)).cuda();opt=torch.optim.AdamW(model.parameters(),lr=5e-4);sc=torch.amp.GradScaler('cuda')
        hist=[]
        for e in range(4):
            model.train()
            for q in groups(len(train),shuffle=True,seed=100+e):step(train,q)
            rec=eval_seg(model,valid);rec['epoch']=e+1;hist.append(rec);print(name,rec,flush=True)
        report['segmentation'][name]={'overfit_before':initial,'overfit_after':overfit,'history':hist,'best':max(hist,key=lambda z:z['dice'])}
        save();del model,opt,sc;gc.collect();torch.cuda.empty_cache()
    del base,train,valid;gc.collect();torch.cuda.empty_cache()
class Cls(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.head=nn.Linear(256,1) if mode=='A' else nn.Sequential(nn.LayerNorm(256 if mode=='B' else 512),nn.Linear(256 if mode=='B' else 512,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
    def forward(self,h,roi=None):
        a=h[-1].mean((2,3))
        if self.mode=='C': a=torch.cat([a,roi],1)
        return self.head(a)[:,0]
def elbow():
    folder=PROJECT/'regional_data_audit/ortho_cohort'
    rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()];rows=[r for r in rows if r['split']=='train' and r['group']=='elbow']
    g=defaultdict(list)
    for r in rows:g[r['duplicate_group']].append(r)
    tr=[];va=[];counts=[0,0];vc=[0,0]
    for k,items in sorted(g.items(),key=lambda q:hashlib.sha256(str(q[0]).encode()).hexdigest()):
        cc=[sum(r['label']==l for r in items) for l in [0,1]]
        if all(counts[l]+cc[l]<=32 for l in [0,1]) and len(tr)<64:
            tr+=items;counts=[counts[l]+cc[l] for l in [0,1]]
        elif all(vc[l]+cc[l]<=12 for l in [0,1]) and len(va)<24:
            va+=items;vc=[vc[l]+cc[l] for l in [0,1]]
    assert counts==[32,32] and vc==[12,12],(counts,vc)
    report['elbow_split']={'train':[r['source_id'] for r in tr],'inner_dev':[r['source_id'] for r in va]}
    base=FractureModel(pretrained=False);base.load_state_dict(wrist['model']);base.cuda().eval()
    train=extract(base,tr,folder,False);valid=extract(base,va,folder,False)
    # Actual trained elbow detector, not a max-pooling proxy. Top predicted region only, no oracle.
    elbow_ck=loadzip('elbow-development-checkpoints.zip','best.pt')
    det=FractureModel(pretrained=False);det.load_state_dict(elbow_ck['model']);det.cuda().eval()
    roi_cache={}
    with torch.no_grad():
        for item in train+valid:
            x=item[0][None].cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                o=det(x)
                bb=o['boxes'][0,int(o['obj'][0].argmax())].float().cpu().tolist()
                x1,y1,x2,y2=bb;cx=(x1+x2)/2;cy=(y1+y2)/2;s=max(.18,min(1.,2*max(x2-x1,y2-y1)))
                n=max(16,min(SIZE,round(s*SIZE)));a=max(0,min(SIZE-n,round(cx*SIZE-n/2)));b=max(0,min(SIZE-n,round(cy*SIZE-n/2)))
                crop=F.interpolate(x[:,:,b:b+n,a:a+n],size=(SIZE,SIZE),mode='bilinear',align_corners=False)
                roi=base.encoder(pixel_values=crop).last_hidden_state.mean((2,3))[0].float().cpu()
            roi_cache[id(item)]=roi
    del det;torch.cuda.empty_cache()
    def getroi(items,q):
        return torch.stack([roi_cache[id(items[i])] for i in q]).cuda()
    for name,mode in [('elbow_V3-A_frozen_linear','A'),('elbow_V3-B_balanced_laststage','B'),('elbow_V3-C_detector_roi','C')]:
        torch.manual_seed(42);model=Cls(mode).cuda()
        if mode=='A':model.head.load_state_dict(base.cls.state_dict())
        # B fine-tunes the last transformer stage, not the entire encoder on a 4GB GPU.
        enc=None
        if mode=='B':
            import copy
            enc=copy.deepcopy(base.encoder).cuda()
            for p in enc.parameters():p.requires_grad_(False)
            for p in enc.encoder.block[-1].parameters():p.requires_grad_(True)
            for p in enc.encoder.layer_norm[-1].parameters():p.requires_grad_(True)
        params=[{'params':model.parameters(),'lr':3e-4}]
        if enc is not None:params.append({'params':[p for p in enc.parameters() if p.requires_grad],'lr':2e-5})
        opt=torch.optim.AdamW(params);hist=[];sc=torch.amp.GradScaler('cuda')
        def predict(items,q):
            x,h,y=batch(items,q,False)
            if enc is not None:h=enc(pixel_values=x,output_hidden_states=True).hidden_states
            return model(h,getroi(items,q) if mode=='C' else None),y
        def evaluate():
            model.eval()
            if enc is not None:enc.eval()
            yy=[];pp=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                for q in groups(len(valid)):
                    p,y=predict(valid,q);pp+=p.float().sigmoid().cpu().tolist();yy+=y.cpu().tolist()
            tn,fp,fn,tp=confusion_matrix(yy,np.asarray(pp)>=.5,labels=[0,1]).ravel()
            return dict(auroc=float(roc_auc_score(yy,pp)),accuracy=float((tn+tp)/len(yy)),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)))
        for e in range(4):
            model.train()
            if enc is not None:enc.train()
            for q in groups(len(train),bs=2,shuffle=True,seed=100+e):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    p,y=predict(train,q);loss=F.binary_cross_entropy_with_logits(p,y)
                assert torch.isfinite(loss)
                sc.scale(loss).backward();sc.step(opt);sc.update()
            rec=evaluate();rec['epoch']=e+1;hist.append(rec);print(name,rec,flush=True)
        report['elbow'][name]={'history':hist,'best':max(hist,key=lambda z:z['auroc'])};save();del model,opt,sc,enc;gc.collect();torch.cuda.empty_cache()
    del base,train,valid;gc.collect();torch.cuda.empty_cache()

try:
    seg();elbow();report['status']='completed';save();print('ALL LOCAL TESTS COMPLETE; no temporary checkpoints or prediction files written',flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);save();raise
