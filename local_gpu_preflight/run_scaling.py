"""Data scaling and crop/augmentation ablations. Reserved cohort stays sealed."""
from pathlib import Path
p=Path(__file__).with_name('run_root_cause_gpu.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    native=native_images')].replace('\nsave()\ndef seed(v):','\ndef seed(v):',1)
exec(compile(prefix,str(p),'exec'))
import time,io,collections,math
prev=json.loads((ROOT/'generalization_metrics.json').read_text())
report={'status':'running','scope':'local development only; reserved and publisher validation/test untouched; no patient independence claim','trials':{},'audit':{},'gate':{'gain':.05,'minimum_dice':.45,'matched_updates':384,'confirmation_required':True}}
def save():
    p=ROOT/'scaling_metrics.tmp';p.write_text(json.dumps(report,indent=2));p.replace(ROOT/'scaling_metrics.json')
save()
folder=PROJECT/'fracatlas_audit/seg_cohort'
rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()]
by={r['source_image']:r for r in rows if r['split']=='train'}
base=prev['split']['train'];dev=prev['split']['selection_dev'];reserve=prev['split']['reserved_dev']
def dh(r):
    with Image.open(folder/r['image']) as im:
        z=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    return sum(int(v)<<i for i,v in enumerate((z[:,1:]>z[:,:-1]).ravel()))
# Avoid near-duplicates with any selection or reserved image; also among added training samples.
seen=[dh(by[n]) for n in base+dev+reserve];added=[]
for n in sorted(set(by)-set(base)-set(dev)-set(reserve),key=lambda n:hashlib.sha256(('scaling-v1:'+n).encode()).hexdigest()):
    h=dh(by[n])
    if any((h^j).bit_count()<=2 for j in seen):continue
    added.append(n);seen.append(h)
    if len(added)==192:break
assert len(added)>=64, len(added)
alltrain=base+added
# If conservative grouping leaves fewer than 256, use the actual count and report it.
sizes=[64,128,min(256,len(alltrain))]
sizes=list(dict.fromkeys(sizes))
report['split']={'train_nested':{str(n):alltrain[:n] for n in sizes},'selection_dev':dev,'reserved_dev':reserve,'near_duplicate_policy':'added samples dHash distance >2 from base/selection/reserve and each other'}
save()
def compact_image(im,m):
    w,h=im.size;scale=min(SIZE/w,SIZE/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(SIZE-nw)//2,(SIZE-nh)//2
    x=Image.new('L',(SIZE,SIZE));x.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
    y=Image.new('L',(SIZE,SIZE));y.paste(m.resize((nw,nh),Image.Resampling.NEAREST),(a,b))
    y=np.array(y)>0;v=np.zeros((SIZE,SIZE),dtype=bool);v[b:b+nh,a:a+nw]=True
    return np.array(x),y,v
def stage(ids,train=False):
    result={}; align=[]; empty=0; area=[]; components=[]; anatomies=collections.Counter()
    for j in range(0,len(ids),4):
        for n,im,m in native_images(ids[j:j+4]):
            full=compact_image(im,m)
            with Image.open(folder/by[n]['mask']) as sm:
                # Compare original polygon rasterization and earlier staged mask at common 512 size.
                dummy=Image.new('L',sm.size)
                sy=compact_image(dummy,sm.convert('L'))[1]
            yy=full[1]
            overlap=(yy&sy).sum();den=yy.sum()+sy.sum()
            align.append(float(2*overlap/max(1,den)));empty+=int(not yy.any())
            area.append(float(yy.sum()/max(1,full[2].sum())))
            labels=[k for k in ['hand','leg','hip','shoulder'] if by[n].get(k)]
            anatomies['+'.join(labels) or 'other']+=1
            if train:
                # Native crop around annotated mask only for training augmentation.
                # Retain full image and sample negative crop where possible.
                c=compact_image(*crop(im,m))
                # A random crop is allowed to be empty: only a genuine exhaustive mask makes it negative.
                w,h=im.size;side=max(64,round(min(w,h)*.4))
                rr=random.Random(int(hashlib.sha256(n.encode()).hexdigest()[:12],16))
                a=rr.randrange(max(1,w-side+1));b=rr.randrange(max(1,h-side+1))
                rect=(a,b,min(w,a+side),min(h,b+side))
                rc=compact_image(im.crop(rect),m.crop(rect))
                result[n]=(full,c,rc)
            else:result[n]=full
    info={'n':len(ids),'staged_vs_native_mask_mean_dice':float(np.mean(align)),'min_dice':float(min(align)),'below_0_8':sum(x<.8 for x in align),'empty_native_masks':empty,'median_foreground_fraction':float(np.median(area)),'anatomy_counts':dict(anatomies)}
    return result,info
tr,report['audit']['train']=stage(alltrain,True)
va,report['audit']['selection_dev']=stage(dev)
save();print('DATA AUDIT',report['audit'],'SIZES',sizes,flush=True)
assert report['audit']['train']['empty_native_masks']==0 and report['audit']['selection_dev']['empty_native_masks']==0
def tensor(a):
    x,y,v=a
    x=torch.from_numpy(x.astype(np.float32)/255).repeat(3,1,1)
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    return x,torch.from_numpy(y.astype(np.float32)),torch.from_numpy(v.astype(np.float32))
def make_batch(ids,rng,mode):
    items=[]
    for n in ids:
        full,c,rc=tr[n];choice=full
        if mode=='crop':
            r=rng.random();choice=c if r<.4 else rc if r<.55 else full
        x,y,v=tensor(choice)
        if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        if mode in ('augment','crop'):
            x=x*rng.uniform(.85,1.15)+rng.uniform(-.15,.15)
            if rng.random()<.3:x=x+torch.randn_like(x)*.025
        items.append((x,y,v))
    return batch_data(items,list(range(len(items))))
evaldata=[tensor(va[n]) for n in dev]
def fit(name,n,mode,sd=42,updates=384):
    seed(sd);rng=random.Random(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    net=Net().cuda();opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in net.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];losses=[];order=[];pos=0;ids=alltrain[:n];skips=0;start=time.time()
    for step in range(1,updates+1):
        if pos>=len(order):
            order=ids.copy();rng.shuffle(order);pos=0
        batch=order[pos:pos+2];pos+=2
        x,y,v=make_batch(batch,rng,mode);net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            p,l=net(x);loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        scale=sc.get_scale();sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
        losses.append(float(loss.detach()))
        if step%64==0 or step==updates:
            rec=evaluate(net,evaldata);rec.update(step=step,train_loss=float(np.mean(losses[-64:])),seconds=round(time.time()-start,1),amp_skips=skips,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            hist.append(rec);print(name,'step',step,'dice',rec['dice'],'precision',rec['pixel_precision_mean'],'recall',rec['pixel_recall_mean'],flush=True)
            report['trials'][name]={'n':n,'mode':mode,'seed':sd,'history':hist,'best':max(hist,key=lambda r:r['dice'])};save()
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
try:
    for n in sizes:fit('full_'+str(n),n,'full')
    n=sizes[-1]
    fit('augmented_'+str(n),n,'augment')
    fit('native_crop_mix_'+str(n),n,'crop')
    ref=report['trials']['full_64']['best']['dice']
    best=max(((k,v) for k,v in report['trials'].items() if k!='full_64'),key=lambda kv:kv[1]['best']['dice'])
    k,v=best
    report['selection']={'reference':ref,'winner':k,'winner_dice':v['best']['dice'],'gain':v['best']['dice']-ref,'passed':v['best']['dice']>=.45 and v['best']['dice']-ref>=.05};save()
    if report['selection']['passed']:
        # Check if improvement repeats, using identical update budget.
        fit('repeat_full_64',64,'full',73)
        fit('repeat_'+k,v['n'],v['mode'],73)
        b=report['trials']['repeat_full_64']['best']['dice'];c=report['trials']['repeat_'+k]['best']['dice']
        report['repeat']={'reference':b,'candidate':c,'gain':c-b,'passed':c>=.45 and c-b>=.05}
    report['status']='completed';report['decision']='reserve confirmation needed before Kaggle' if report.get('repeat',{}).get('passed') else 'no scaling gate passed yet; inspect results'
    save();print('SCALING FINISHED',report['decision'],flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);save();raise
