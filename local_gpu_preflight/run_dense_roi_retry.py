"""Corrected dense-proposal ROI comparison. Preserve original pilot. No trained weights saved."""
from pathlib import Path
p=Path(__file__).with_name('run_localization_pilot.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    sca=')]
prefix=prefix.replace("'localization_pilot.tmp'","'dense_roi_retry.tmp'").replace("'localization_pilot.json'","'dense_roi_retry.json'")
exec(compile(prefix,str(p),'exec'))
report={'status':'running','scope':'same 256/24 selection cohort; no publisher test/validation or reserved confirmation evaluation; no clinical claim','localization':{},'segmentation':{},'gate':{'coverage':.90,'iou50_recall':.35,'max_mean_crop_area':.40,'dice_gain':.05,'two_seed_repeat':True}}
save()
previous=json.loads((D/'localization_pilot.json').read_text())
def passes(m):
    return m['mean_coverage']>=.90 and m['iou50_recall']>=.35 and m['mean_valid_area']<=.40
def choose(metrics):
    eligible=[k for k,m in metrics.items() if passes(m)]
    if not eligible:return None
    return max(eligible,key=lambda k:(metrics[k]['iou50_recall'],-metrics[k]['mean_valid_area'],metrics[k]['mean_coverage']))
assert choose({k:previous['localization'][k]['final'] for k in ['legacy','dense']})=='dense'
# Rebuild identical original crop policy first, then compare two prespecified adaptive policies.
original_crop=crop_rect
def adaptive_rect(box,rng=None,factor=2.2):
    if factor==2.2:return original_crop(box,rng)
    x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2
    side=max(.12,min(.55,factor*max(x2-x1,y2-y1)))
    if rng:
        side=np.clip(side*rng.uniform(.85,1.20),.10,.60);cx+=rng.uniform(-.12,.12)*side;cy+=rng.uniform(-.12,.12)*side
    n=int(np.clip(round(side*N/2)*2,32,N));a=int(np.clip(round((cx*N-n/2)/2)*2,0,N-n));b=int(np.clip(round((cy*N-n/2)/2)*2,0,N-n))
    return a,b,a+n,b+n
def fit_full_repro(sd,steps):
    seed(sd);rng=random.Random(sd);net=Net().cuda()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');order=[];pos=0;hist=[];torch.cuda.reset_peak_memory_stats()
    for step in range(1,steps+1):
        if pos>=len(order):order=list(range(len(tr_full)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2;x,y,v=batch(tr_full,ix)
        if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
        if step%256==0:
            rec={'step':step,'full':score(full_prob(net)),'peak_mib':torch.cuda.max_memory_allocated()/2**20};hist.append(rec)
            report['segmentation']['full_'+str(sd)]={'history':hist,'final':rec};save();print('FULL',sd,step,rec['full']['dice'],flush=True)
    ret=full_prob(net);del net,opt,sc;gc.collect();torch.cuda.empty_cache();return ret
@torch.no_grad()
def predict_roi(net,proposals,factor):
    net.eval();out=[];seen=[]
    for row,pr in zip(va_native,proposals):
        dst=np.zeros((512,512),np.float32);cover=np.zeros_like(dst,dtype=bool)
        for box,_ in pr:
            a,b,c,d=adaptive_rect(box,factor=factor);x,_,_=unpack(transform_item(row,(a,b,c,d)))
            with torch.autocast('cuda',dtype=torch.float16):p=net(x[None].cuda())[0].float().sigmoid()[0].cpu().numpy()
            a,b,c,d=a//2,b//2,c//2,d//2
            q=cv2.resize(p,(c-a,d-b),interpolation=cv2.INTER_LINEAR);dst[b:d,a:c]=np.maximum(dst[b:d,a:c],q);cover[b:d,a:c]=1
        out.append(dst);seen.append(cover)
    return out,seen
def eval_roi(net,vap,glob,factors,weights):
    oracle,_=predict_roi(net,[[(b,1.) for b in row[3]] for row in va_native],2.2)
    rec={'oracle':score(oracle),'recipes':{}}
    for f in factors:
        local,seen=predict_roi(net,vap,f)
        rec['recipes'][str(f)]={'roi_only':score(local),'fusion':{}}
        for w in weights:
            fused=[np.where(m,w*p+(1-w)*q,q) for p,m,q in zip(local,seen,glob)]
            rec['recipes'][str(f)]['fusion'][str(w)]=score(fused)
    return rec
def train_roi(sd,steps,trp,vap,glob,factors,weights):
    seed(sd);rng=random.Random(sd);net=Net().cuda()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');order=[];pos=0;hist=[];torch.cuda.reset_peak_memory_stats()
    for step in range(1,steps+1):
        if pos>=len(order):order=list(range(len(tr_native)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2;items=[]
        for i in ix:
            row=tr_native[i];boxes=trp[i]
            if boxes and rng.random()<.25:box=rng.choice(boxes)[0]
            else:box=rng.choice(row[3])
            items.append(transform_item(row,original_crop(box,rng)))
        x,y,v=batch(items,list(range(len(items))))
        if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
        if step%256==0:
            rec=eval_roi(net,vap,glob,factors,weights);rec.update(step=step,peak_mib=torch.cuda.max_memory_allocated()/2**20);hist.append(rec)
            report['segmentation']['roi_'+str(sd)]={'history':hist,'final':rec};save()
            print('ROI',sd,step,'oracle',rec['oracle']['dice'],'recipes',[(f,v['roi_only']['dice'],[(w,z['dice']) for w,z in v['fusion'].items()]) for f,v in rec['recipes'].items()],flush=True)
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
try:
    sca=json.loads((ROOT/'equal_epoch_metrics.json').read_text());gen=json.loads((ROOT/'generalization_metrics.json').read_text());ens=json.loads((D/'teacher_ensemble.json').read_text())
    ids=sca['split']['train_nested']['256'];dev_ids=gen['split']['selection_dev'];reserve=set(gen['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert ids==previous['split']['train'] and dev_ids==previous['split']['dev'] and not set(ids)&(set(dev_ids)|reserve)
    report['split']={'train':ids,'dev':dev_ids,'excluded_confirmation_count':len(reserve)}
    report['policy']={'detector':'gate qualified dense only','factor_candidates':[1.6,2.2,3.0],'fusion_weights':[.35,.65],'fixed_final_step':768,'repeat_seed':73,'old_selection_error':'coverage prioritized ahead of required IoU recall'};save()
    tr_native=stage_native(ids);va_native=stage_native(dev_ids);tr_full=[transform_item(r) for r in tr_native];va_full=[transform_item(r) for r in va_native]
    # Original fit function writes under dense; rename receipt immediately after each seed.
    def run_dense(sd):
        pr=fit_detector('dense',sd,768)
        m=report['localization'].pop('dense');report['localization']['dense_'+str(sd)]=m
        report['localization']['dense_'+str(sd)]['passed']=passes(m['final']);save()
        return pr
    trp,vap=run_dense(42)
    loc=report['localization']['dense_42']['final']
    report['selected_detector']=choose({'dense':loc});save()
    if not passes(loc):
        report['status']='completed';report['decision']='dense detector did not reproduce localization gate';save()
    else:
        glob=fit_full_repro(42,768)
        b=report['segmentation']['full_42']['final']['full']['dice']
        report['baseline_reproduction_delta']=b-previous['comparison']['full_dice'];save()
        train_roi(42,768,trp,vap,glob,[1.6,2.2,3.0],[.35,.65])
        r=report['segmentation']['roi_42']['final'];options=[]
        for f,v in r['recipes'].items():
            for w,z in v['fusion'].items():options.append((z['dice'],f,w))
        _,f,w=max(options)
        v=r['recipes'][f];q=v['fusion'][w]['dice'];ref=r['recipes']['2.2']['fusion']['0.65']['dice']
        report['comparison']={'full_dice':b,'fixed_original_crop_fusion':ref,'roi_only':v['roi_only']['dice'],'oracle':r['oracle']['dice'],'selected_factor':float(f),'selected_fusion':float(w),'fused_dice':q,'gain':q-b,'passed':q-b>=.05};save()
        if q-b>=.05:
            trp,vap=run_dense(73);loc=report['localization']['dense_73']['final']
            if passes(loc):
                glob=fit_full_repro(73,768);train_roi(73,768,trp,vap,glob,[float(f)],[float(w)])
                b2=report['segmentation']['full_73']['final']['full']['dice'];q2=report['segmentation']['roi_73']['final']['recipes'][f]['fusion'][w]['dice']
                report['repeat']={'full_dice':b2,'fused_dice':q2,'gain':q2-b2,'passed':q2-b2>=.05};save()
            else:report['repeat']={'passed':False,'reason':'localization gate failed'}
        report['status']='completed';report['decision']='repeat passed; untouched confirmation required before Kaggle' if report.get('repeat',{}).get('passed') else 'no qualified ROI candidate; preserve receipts';save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
