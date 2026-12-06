"""Root-cause experiment. No checkpoint or image outputs. Oracle ROI is diagnostic only."""
from pathlib import Path
p=Path(__file__).with_name('run_preflight.py')
s=p.read_text(encoding='utf-8')
exec(compile(s[:s.rindex('\ntry:\n    seg();elbow();')],str(p),'exec'))
import io,copy
from PIL import ImageDraw
from collections import defaultdict
old=json.loads((ROOT/'metrics.json').read_text())
report={'status':'running','scope':'training-only eight-image capacity diagnostics; no independent validation; no FracAtlas-trained initialization','trials':{},'source_ids':old['segmentation_split']['train'][:8],'capacity_gate':.85}
def save():
    p=ROOT/'root_cause_gpu_metrics.tmp'
    p.write_text(json.dumps(report,indent=2)); p.replace(ROOT/'root_cause_gpu_metrics.json')
save()
def seed(v):
    random.seed(v);np.random.seed(v);torch.manual_seed(v)
SIZE=512
def letterbox(im,mask):
    w,h=im.size; scale=min(SIZE/w,SIZE/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale)); a,b=(SIZE-nw)//2,(SIZE-nh)//2
    xx=Image.new('L',(SIZE,SIZE));xx.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
    yy=Image.new('L',(SIZE,SIZE));yy.paste(mask.resize((nw,nh),Image.Resampling.NEAREST),(a,b))
    x=torch.from_numpy(np.array(xx,dtype=np.float32)/255).repeat(3,1,1)
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    y=torch.from_numpy((np.array(yy)>0).astype(np.float32));v=torch.zeros_like(y);v[b:b+nh,a:a+nw]=1
    assert y.sum()>0
    return x,y,v
def native_images(ids):
    with zipfile.ZipFile(PROJECT/'fracatlas_audit/FracAtlas.zip') as z:
        c=json.loads(z.read('FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'))
        by={i['file_name']:i for i in c['images']}; polys=defaultdict(list)
        for a in c['annotations']:polys[a['image_id']].extend(a['segmentation'])
        out=[]
        for name in ids:
            row=by[name];im=Image.open(io.BytesIO(z.read('FracAtlas/images/Fractured/'+name))).convert('L')
            assert im.size==(row['width'],row['height'])
            mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
            for poly in polys[row['id']]:
                draw.polygon(list(zip(poly[::2],poly[1::2])),fill=255)
            assert mask.getbbox()
            out.append((name,im,mask))
    return out
def crop(im,mask):
    x1,y1,x2,y2=mask.getbbox();w,h=im.size
    side=min(max(w,h),max(96,round(2.2*max(x2-x1,y2-y1))))
    cx=(x1+x2)/2;cy=(y1+y2)/2
    a=max(0,min(max(0,w-side),round(cx-side/2)));b=max(0,min(max(0,h-side),round(cy-side/2)))
    rect=(a,b,min(w,a+side),min(h,b+side))
    return im.crop(rect),mask.crop(rect)
class Net(nn.Module):
    def __init__(self,residual=True):
        super().__init__()
        base=FractureModel(pretrained=False);base.load_state_dict(wrist['model']);self.encoder=base.encoder
        self.head=New(True,True);self.residual=residual
        if residual:
            self.legacy=Legacy(base)
            nn.init.zeros_(self.head.fin[-1].weight);nn.init.zeros_(self.head.fin[-1].bias)
    def forward(self,x):
        h=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        p,l=self.head(h,x)
        if self.residual:p=p+self.legacy(h,x)[0]
        return p,l
def objective(p,y,v,l,mode):
    if mode=='old':return loss_fn(p,y,v,l,True)
    p=p.float();pr=p.sigmoid();dim=(1,2)
    pos=y*v;neg=(1-y)*v;fg=pos.sum(dim);bg=neg.sum(dim)
    # Capped sqrt prevalence correction avoids extreme positive overprediction.
    w=(bg/fg.clamp_min(1)).sqrt().clamp(1,32)
    bce=F.binary_cross_entropy_with_logits(p,y,reduction='none')
    bce=(bce*(neg+w[:,None,None]*pos)).sum(dim)/(bg+w*fg).clamp_min(1)
    inter=(pr*pos).sum(dim);den=(pr*v).sum(dim)+fg
    dl=1-(2*inter+1)/(den+1)
    tl=F.adaptive_max_pool2d(y[:,None],l.shape[-2:])[:,0]
    vl=F.adaptive_avg_pool2d(v[:,None],l.shape[-2:])[:,0]>.5
    local=F.binary_cross_entropy_with_logits(l.float(),tl,reduction='none')
    a=tl*vl;b=(1-tl)*vl
    local=.5*(local*a).sum()/a.sum().clamp_min(1)+.5*(local*b).sum()/b.sum().clamp_min(1)
    return (bce+dl).mean()+.1*local
def batch_data(data,idx):
    return tuple(torch.stack([data[i][j] for i in idx]).cuda() for j in range(3))
@torch.no_grad()
def evaluate(net,data):
    net.eval();ds=[];f=[];soft=[];precision=[];recall=[]
    for idx in groups(len(data),bs=2):
        x,y,v=batch_data(data,idx)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x)
        p=p.float();ds+=dice(p,y,v)
        a=(p.sigmoid()>=.5)&v.bool();b=y.bool()&v.bool();tp=(a&b).sum((1,2))
        precision+=(tp/a.sum((1,2)).clamp_min(1)).cpu().tolist()
        recall+=(tp/b.sum((1,2)).clamp_min(1)).cpu().tolist()
        f+=(a.sum((1,2))/v.sum((1,2)).clamp_min(1)).cpu().tolist()
        q=p.sigmoid()*v;soft+=((2*(q*y).sum((1,2)))/(q.sum((1,2))+y.sum((1,2))).clamp_min(1)).cpu().tolist()
    return {'dice':float(np.mean(ds)),'min_dice':float(min(ds)),'per_image_dice':ds,'pixel_precision_mean':float(np.mean(precision)),'pixel_recall_mean':float(np.mean(recall)),'predicted_fraction':float(np.mean(f)),'soft_dice':float(np.mean(soft))}
def trial(name,data,mode,lr_encoder,lr_head,steps=240):
    seed(42);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    net=Net().cuda();opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':lr_encoder},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':lr_head}],weight_decay=0)
    sc=torch.amp.GradScaler('cuda');hist=[];initial=evaluate(net,data);print(name,'initial',initial,flush=True)
    updates=0;skipped=0;losses=[]
    for k in range(steps):
        net.train()
        idx=[2*(k%4),2*(k%4)+1]
        x,y,v=batch_data(data,idx);opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,mode)
        assert torch.isfinite(loss),name
        scale=sc.get_scale();sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        sc.step(opt);sc.update();skipped+=int(sc.get_scale()<scale);updates+=1
        losses.append(float(loss.detach()))
        if (k+1)%40==0:
            rec=evaluate(net,data);rec.update(step=k+1,loss=float(np.mean(losses)),amp_skips=skipped,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            hist.append(rec);print(name,rec,flush=True)
            report['trials'][name]={'initial':initial,'history':hist,'best':max(hist,key=lambda r:r['dice']),'oracle_crop':name.startswith('oracle'),'loss':mode,'learning_rates':[lr_encoder,lr_head]};save()
            if rec['dice']>=.95 and rec['min_dice']>=.85:break
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
try:
    native=native_images(report['source_ids'])
    full=[letterbox(im,m) for _,im,m in native]
    roi=[letterbox(*crop(im,m)) for _,im,m in native]
    # Perfect target-logit sanity test, not a model performance result.
    for tag,ds in [('full',full),('oracle_crop',roi)]:
        x,y,v=batch_data(ds,list(range(8)))
        assert min(dice(20*(2*y-1),y,v))==1.
        report[tag+'_target_fraction']=float((y.sum((1,2))/v.sum((1,2))).mean())
    del native,x,y,v;torch.cuda.empty_cache()
    print('Target sanity passed; foreground fractions',report['full_target_fraction'],report['oracle_crop_target_fraction'],flush=True);save()
    # Isolate stronger optimization versus image scale with matched model/steps.
    for args in [('full_old_optimizer',full,'old',2e-5,3e-4),('full_strong_optimizer',full,'balanced',3e-4,1e-3),('oracle_native_crop',roi,'balanced',3e-4,1e-3)]:
        trial(*args)
    r=report['trials'];f=r['full_strong_optimizer']['best']['dice'];c=r['oracle_native_crop']['best']['dice'];b=r['full_old_optimizer']['best']['dice']
    report['diagnosis']={'optimization_improvement':f-b,'crop_improvement_over_strong_full':c-f,'full_capacity_pass':f>=.85,'oracle_capacity_pass':c>=.85,'decision':'full model can fit examples; pursue matched held-in development trials' if f>=.85 else ('crop can fit but full cannot; prioritize prediction-driven ROI and detector recall' if c>=.85 else 'neither can fit; inspect optimization, label alignment and decoder capacity before scaling')}
    report['status']='completed';save();print('ROOT CAUSE FINISHED',report['diagnosis'],flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);save();raise
