from pathlib import Path
p=Path(__file__).with_name('run_root_cause_gpu.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    native=native_images')]
prefix=prefix.replace('\nsave()\ndef seed(v):','\ndef seed(v):',1)
exec(compile(prefix,str(p),'exec'))
import time
report={'status':'running','scope':'local development only; publisher validation and test excluded; patient IDs unavailable','trials':{},'gates':{'minimum_dice_gain':.05,'minimum_development_dice':.45,'two_seed_confirmation':True}}
def save():
    p=ROOT/'generalization_metrics.tmp'
    p.write_text(json.dumps(report,indent=2));p.replace(ROOT/'generalization_metrics.json')
save()
folder=PROJECT/'fracatlas_audit/seg_cohort'
rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()]
by={r['source_image']:r for r in rows if r['split']=='train'}
train=old['segmentation_split']['train']; dev=old['segmentation_split']['inner_dev']
assert len(train)==64 and len(dev)==24 and not set(train)&set(dev)
# Reserve a second development subset from the original training partition only.
# Reject near-duplicates against both prior subsets, as well as within reserve.
def dh(r):
    with Image.open(folder/r['image']) as im:
        z=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    return sum(int(v)<<i for i,v in enumerate((z[:,1:]>z[:,:-1]).ravel()))
seen=[dh(by[x]) for x in train+dev];reserve=[]
for n in sorted(set(by)-set(train)-set(dev),key=lambda n:hashlib.sha256(('reserve-v1:'+n).encode()).hexdigest()):
    h=dh(by[n])
    if any((h^j).bit_count()<=2 for j in seen):continue
    reserve.append(n);seen.append(h)
    if len(reserve)==24:break
assert len(reserve)==24
report['split']={'train':train,'selection_dev':dev,'reserved_dev':reserve,'method':'same prior local train/dev; reserve hash-selected, dHash <=2 rejected against all prior selected records and other reserve records'}
save()
def stage(ids):
    # Native polygon masks rasterized at source resolution; no crop used for inference.
    result=[]
    for j in range(0,len(ids),4):
        result += [letterbox(im,m) for _,im,m in native_images(ids[j:j+4])]
    return result
print('Staging native full images: 64 training, 24 selection development; reserve unopened by models',flush=True)
tr=stage(train);va=stage(dev)
def compact(m):
    return {k:v for k,v in m.items() if k!='per_image_dice'}
def fit(name,mode,sd,epochs,reserved=None):
    seed(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    net=Net().cuda()
    rates=(2e-5,3e-4) if mode=='old' else (3e-4,1e-3)
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':rates[0]},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':rates[1]}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];best_score=-1;best_state=None;skips=0
    start=time.time()
    for e in range(epochs):
        net.train();order=list(range(len(tr)));random.Random(sd+e).shuffle(order);losses=[]
        for k in range(0,len(order),2):
            x,y,v=batch_data(tr,order[k:k+2])
            if random.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,mode)
            assert torch.isfinite(loss)
            scale=sc.get_scale();sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
            skips+=int(sc.get_scale()<scale);losses.append(float(loss.detach()))
        rec=compact(evaluate(net,va));rec.update(epoch=e+1,train_loss=float(np.mean(losses)),amp_skips=skips,seconds=round(time.time()-start,1),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        hist.append(rec);print(name,rec,flush=True)
        if rec['dice']>best_score:
            best_score=rec['dice'];best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        report['trials'][name]={'mode':mode,'seed':sd,'history':hist,'best':max(hist,key=lambda r:r['dice'])}
        save()
    if reserved is not None:
        net.load_state_dict(best_state)
        report['trials'][name]['reserved']=compact(evaluate(net,reserved));save()
        print(name,'reserved result',report['trials'][name]['reserved'],flush=True)
    del best_state,net,opt,sc;gc.collect();torch.cuda.empty_cache()
try:
    # Same architecture, data, 512px resolution, epoch count, batch size and seed;
    # only optimizer rates + loss recipe differ. Second seed repeats both recipes.
    for sd in [42,73]:
        fit('baseline_seed'+str(sd),'old',sd,12)
        fit('strong_seed'+str(sd),'balanced',sd,12)
    b=[report['trials']['baseline_seed'+str(sd)]['best']['dice'] for sd in [42,73]]
    n=[report['trials']['strong_seed'+str(sd)]['best']['dice'] for sd in [42,73]]
    gain=[a-z for a,z in zip(n,b)]
    report['matched_comparison']={'baseline':b,'strong':n,'gains':gain,'passed':all(g>=.05 for g in gain) and min(n)>=.45};save()
    # Only if selection gate passes, freeze recipe, train two more fixed matched runs,
    # and evaluate the reserved development data at checkpoints selected on selection dev.
    if report['matched_comparison']['passed']:
        print('Selection gate passed; opening reserved development cohort for confirmation',flush=True)
        hold=stage(reserve)
        fit('confirmation_baseline','old',101,12,hold)
        fit('confirmation_strong','balanced',101,12,hold)
        b=report['trials']['confirmation_baseline']['reserved']['dice'];n=report['trials']['confirmation_strong']['reserved']['dice']
        report['confirmation']={'baseline':b,'strong':n,'gain':n-b,'passed':n>=.45 and n-b>=.05}
    report['status']='completed'
    report['decision']='eligible for full-data research scaling, not clinical release' if report.get('confirmation',{}).get('passed') else 'do not submit; revise approach or training evidence'
    save();print('GENERALIZATION FINISHED',report['decision'],flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);save();raise
