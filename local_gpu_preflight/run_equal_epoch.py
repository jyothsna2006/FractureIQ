"""Equal-epoch scaling and matched frozen encoder probes. No saved trained weights."""
from pathlib import Path
p=Path(__file__).with_name('run_scaling.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    for n in sizes:')]
# Use a separate receipt; never overwrite earlier experiments.
prefix=prefix.replace("'scaling_metrics.tmp'","'equal_epoch_metrics.tmp'").replace("'scaling_metrics.json'","'equal_epoch_metrics.json'")
exec(compile(prefix,str(p),'exec'))
report['scope']='equal-epoch scaling and frozen encoder comparisons; local selection dev only; reserve untouched'
report['gate']={'minimum_dice':.45,'gain_vs_matched_reference':.05,'repeat_and_reserve_required':True}
report['encoder_probes']={};report['errors']={}
save()
# Existing full-image reference fit, with equal 20 epochs; retain exact optimizer/loss.
def safe(name,fn,*args):
    try:fn(*args)
    except Exception as e:
        report['errors'][name]=repr(e);save();print('FAILED',name,repr(e),flush=True);gc.collect();torch.cuda.empty_cache()
def equal(n):
    fit('equal_epoch_full_'+str(n),n,'full',42,20*(n//2))
def region_fit(name,ids,epochs=20):
    seed(42);rng=random.Random(42);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    net=Net().cuda()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in net.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[]
    handdev=[tensor(va[n]) for n in dev if by[n]['hand']]
    for e in range(epochs):
        order=ids.copy();rng.shuffle(order);net.train();ls=[]
        for j in range(0,len(order),2):
            x,y,v=make_batch(order[j:j+2],rng,'full');opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss)
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update();ls.append(float(loss.detach()))
        rec=evaluate(net,handdev);rec.update(epoch=e+1,train_loss=float(np.mean(ls)))
        hist.append(rec);report['trials'][name]={'n':len(ids),'scope':'hand-flagged validation images only','ids':ids,'history':hist,'best':max(hist,key=lambda r:r['dice'])};save()
        print(name,'epoch',e+1,'hand dice',rec['dice'],flush=True)
    del net,opt,sc;gc.collect();torch.cuda.empty_cache()
def encoder_probe(name,repo=None):
    from transformers import AutoModel,AutoImageProcessor
    from huggingface_hub import HfApi
    seed(42)
    # 448px divisible by 14 and 32. Same training/selection cases and output resolution.
    ids=alltrain[:128];target=dev
    assert len(ids)==128
    cache_dir=ROOT/'temporary_pretrained_cache'
    if repo:
        rev=HfApi().model_info(repo).sha
        processor=AutoImageProcessor.from_pretrained(repo,revision=rev,cache_dir=str(cache_dir),trust_remote_code=False)
        enc=AutoModel.from_pretrained(repo,revision=rev,cache_dir=str(cache_dir),trust_remote_code=False,use_safetensors=True).cuda().eval()
        means=torch.tensor(processor.image_mean).view(1,3,1,1).cuda();stds=torch.tensor(processor.image_std).view(1,3,1,1).cuda()
        channels=enc.config.hidden_size
    else:
        rev='wrist joint epoch 8'
        net=FractureModel(pretrained=False);net.load_state_dict(wrist['model']);enc=net.encoder.cuda().eval();del net
        means=torch.tensor([.485,.456,.406]).view(1,3,1,1).cuda();stds=torch.tensor([.229,.224,.225]).view(1,3,1,1).cuda();channels=256
    for par in enc.parameters():par.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    feats={}
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for n in ids+target:
            a=tr[n][0] if n in tr else va[n]
            x=torch.from_numpy(a[0].astype(np.float32)/255)[None,None].cuda().repeat(1,3,1,1)
            x=F.interpolate(x,size=(448,448),mode='bilinear',align_corners=False);x=(x-means)/stds
            h=enc(pixel_values=x).last_hidden_state
            if repo:
                g=448//int(enc.config.patch_size)
                h=h[:,-g*g:,:].transpose(1,2).reshape(1,channels,g,g)
            h=F.interpolate(h.float(),size=(32,32),mode='bilinear',align_corners=False)
            assert torch.isfinite(h).all()
            feats[n]=h[0].half().cpu()
    peak=torch.cuda.max_memory_allocated()/2**20
    del enc;gc.collect();torch.cuda.empty_cache()
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.project=nn.Conv2d(channels,32,1);self.b=nn.Sequential(nn.GroupNorm(4,32),nn.GELU(),Block(32,32),nn.Conv2d(32,1,1))
        def forward(self,f):
            return F.interpolate(self.b(self.project(f)),size=(512,512),mode='bilinear',align_corners=False)[:,0]
    seed(42);head=Head().cuda();opt=torch.optim.AdamW(head.parameters(),lr=5e-4);sc=torch.amp.GradScaler('cuda');hist=[]
    def get(ids):
        data=[tr[n][0] if n in tr else va[n] for n in ids]
        y=torch.from_numpy(np.stack([a[1] for a in data]).astype(np.float32)).cuda()
        v=torch.from_numpy(np.stack([a[2] for a in data]).astype(np.float32)).cuda()
        f=torch.stack([feats[n] for n in ids]).cuda()
        return f,y,v
    for e in range(12):
        head.train();order=ids.copy();random.Random(42+e).shuffle(order)
        for j in range(0,len(order),4):
            f,y,v=get(order[j:j+4]);opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p=head(f);loss=loss_fn(p,y,v,None,False)
            assert torch.isfinite(loss)
            sc.scale(loss).backward();sc.step(opt);sc.update()
        head.eval();ds=[];hs=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for j in range(0,len(target),4):
                q=target[j:j+4];f,y,v=get(q);d=dice(head(f).float(),y,v);ds+=d;hs += [x for n,x in zip(q,d) if by[n]['hand']]
        rec={'epoch':e+1,'dice':float(np.mean(ds)),'hand_flag_dice':float(np.mean(hs))}
        hist.append(rec)
        report['encoder_probes'][name]={'repository':repo,'revision':rev,'frozen':True,'input':448,'feature_grid':32,'channels':channels,'extract_peak_mib':peak,'history':hist,'best':max(hist,key=lambda r:r['dice'])};save()
        print(name,rec,flush=True)
    del head,opt,sc,feats;gc.collect();torch.cuda.empty_cache()
try:
    for n in [64,128,256]:safe('equal_epoch_'+str(n),equal,n)
    hands=[n for n in alltrain if by[n]['hand']][:128]
    assert len(hands)==128
    safe('region_mixed',region_fit,'region_mixed_128',alltrain[:128])
    safe('region_hand',region_fit,'region_hand_128',hands)
    for name,repo in [('MiT_B0_frozen',None),('DINOv2_base','facebook/dinov2-base'),('RAD_DINO','microsoft/rad-dino')]:
        safe(name,encoder_probe,name,repo)
    report['status']='completed_with_errors' if report['errors'] else 'completed'
    report['decision']='compare matched results; no automatic Kaggle submission or reserve evaluation'
    save();print('EQUAL EPOCH AND ENCODER PROBES FINISHED',flush=True)
finally:
    # Only this experiment's isolated pretrained-download cache; source archives and checkpoints untouched.
    import shutil
    q=ROOT/'temporary_pretrained_cache'
    if q.exists():shutil.rmtree(q)
