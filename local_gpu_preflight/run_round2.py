"""Round 2: controlled end-to-end GPU trials; no local checkpoints."""
from pathlib import Path
p=Path(__file__).with_name('run_preflight.py')
# Reuse exact tested utilities, without executing round 1's experiments.
s=p.read_text(encoding='utf-8')
exec(compile(s[:s.rindex('\ntry:\n    seg();elbow();')],str(p),'exec'))
import copy
old=json.loads((ROOT/'metrics.json').read_text(encoding='utf-8'))
report={'status':'running','scope':'architecture development, same prior inner-development subsets; no independent performance claim','initialization':'wrist joint epoch 8 only for segmentation; no FracAtlas-trained weights','device':torch.cuda.get_device_name(0),'segmentation':{},'elbow':{}}
def save():
    q=ROOT/'round2_metrics.tmp'
    q.write_text(json.dumps(report,indent=2),encoding='utf-8')
    q.replace(ROOT/'round2_metrics.json')
save()
def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
def select_rows():
    folder=PROJECT/'fracatlas_audit/seg_cohort'
    rows=[json.loads(x) for x in (folder/'manifest.jsonl').read_text().splitlines()]
    by={r['source_image']:r for r in rows if r['split']=='train'}
    split=old['segmentation_split']
    assert not set(split['train'])&set(split['inner_dev'])
    return folder,[by[x] for x in split['train']],[by[x] for x in split['inner_dev']]
class EndSeg(nn.Module):
    def __init__(self,kind):
        super().__init__()
        base=FractureModel(pretrained=False);base.load_state_dict(wrist['model'])
        self.encoder=base.encoder
        self.kind=kind
        if kind=='legacy':self.head=Legacy(base)
        elif kind=='boundary':self.head=New(True,False)
        elif kind=='combined':self.head=New(True,True)
        elif kind=='residual':
            self.head=New(True,True);self.legacy=Legacy(base)
            nn.init.zeros_(self.head.fin[-1].weight);nn.init.zeros_(self.head.fin[-1].bias)
        del base
    def forward(self,x):
        h=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        p,l=self.head(h,x)
        if self.kind=='residual':p=p+self.legacy(h,x)[0]
        return p,l
def load_seg_data(size):
    global SIZE
    SIZE=size
    folder,tr,va=select_rows()
    return [[read_image(folder/r['image'],folder/r['mask']) for r in group] for group in [tr,va]]
def seg_batch(items,i,augment=False):
    x,y,v=items[i]
    if augment and random.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
    return x[None].cuda(),y[None].cuda(),v[None].cuda()
@torch.no_grad()
def eval_end(net,items):
    net.eval();ds=[];hits=[];fg=[]
    for i in range(len(items)):
        x,y,v=seg_batch(items,i)
        with torch.autocast('cuda',dtype=torch.float16):p,l=net(x)
        ds+=dice(p.float(),y,v)
        fg.append(float(((p.sigmoid()>=.5)*v).sum()/v.sum().clamp_min(1)))
        if l is not None:
            a=l[0];j=int(a.flatten().argmax());t=F.adaptive_max_pool2d(y[:,None],a.shape)[0,0];hits.append(float(t[j//a.shape[1],j%a.shape[1]]))
    return dict(dice=float(np.mean(ds)),median_dice=float(np.median(ds)),zero_dice_count=sum(x==0 for x in ds),foreground_fraction=float(np.mean(fg)),top1_hit=float(np.mean(hits)) if hits else None)
def run_seg(name,kind,size,epochs,sd=42,overfit=False):
    seed(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    train,val=load_seg_data(size)
    if overfit:train=train[:8];val=train
    model=EndSeg(kind).cuda()
    params=[{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in model.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}]
    opt=torch.optim.AdamW(params,weight_decay=.01);sc=torch.amp.GradScaler('cuda')
    hist=[];initial=eval_end(model,val)
    print(name,'initial',initial,flush=True)
    for e in range(epochs):
        model.train();losses=[];order=list(range(len(train)));random.Random(sd+e).shuffle(order)
        opt.zero_grad(set_to_none=True)
        for k,i in enumerate(order):
            x,y,v=seg_batch(train,i,True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=model(x);loss=loss_fn(p,y,v,l,kind!='legacy')
            assert torch.isfinite(loss),name
            sc.scale(loss/4).backward()
            if (k+1)%4==0 or k+1==len(order):
                sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);sc.step(opt);sc.update();opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        rec=eval_end(model,val);rec.update(epoch=e+1,train_loss=float(np.mean(losses)),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        hist.append(rec);print(name,rec,flush=True)
        report['segmentation'][name]={'kind':kind,'size':size,'seed':sd,'overfit_only':overfit,'initial':initial,'history':hist,'best':max(hist,key=lambda x:x['dice'])}
        save()
    del model,opt,sc,train,val;gc.collect();torch.cuda.empty_cache()
def run_elbow(name,init,full_finetune,spatial,epochs=6,sd=42):
    global SIZE
    SIZE=320;seed(sd);torch.cuda.empty_cache()
    folder=PROJECT/'regional_data_audit/ortho_cohort'
    rows=[json.loads(x) for x in (folder/'manifest.jsonl').read_text().splitlines()]
    by={r['source_id']:r for r in rows if r['split']=='train' and r['group']=='elbow'}
    spl=old['elbow_split'];tr=[by[x] for x in spl['train']];va=[by[x] for x in spl['inner_dev']]
    data=[[(read_image(folder/r['image']),float(r['label'])) for r in part] for part in [tr,va]]
    base=FractureModel(pretrained=False)
    if init=='elbow_detector':base.load_state_dict(loadzip('elbow-development-checkpoints.zip','best.pt')['model'])
    else:base.load_state_dict(wrist['model'])
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=base.encoder
            self.head=nn.Sequential(nn.LayerNorm(512 if spatial else 256),nn.Linear(512 if spatial else 256,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
        def forward(self,x):
            h=self.encoder(pixel_values=x).last_hidden_state
            g=h.mean((2,3))
            if spatial:g=torch.cat([g,h.amax((2,3))],1)
            return self.head(g)[:,0]
    model=Model().cuda();del base
    if not full_finetune:
        for p in model.encoder.parameters():p.requires_grad_(False)
        for p in model.encoder.encoder.block[-1].parameters():p.requires_grad_(True)
        for p in model.encoder.encoder.layer_norm[-1].parameters():p.requires_grad_(True)
    opt=torch.optim.AdamW([{'params':[p for p in model.encoder.parameters() if p.requires_grad],'lr':3e-5},{'params':model.head.parameters(),'lr':3e-4}])
    sc=torch.amp.GradScaler('cuda');hist=[]
    for e in range(epochs):
        model.train();order=list(range(len(data[0])));random.Random(sd+e).shuffle(order);opt.zero_grad(set_to_none=True)
        for k,i in enumerate(order):
            x,y=data[0][i]
            if random.random()<.5:x=x.flip(-1)
            x=x[None].cuda();y=torch.tensor([y],device='cuda')
            with torch.autocast('cuda',dtype=torch.float16):loss=F.binary_cross_entropy_with_logits(model(x),y)
            assert torch.isfinite(loss);sc.scale(loss/4).backward()
            if (k+1)%4==0 or k+1==len(order):
                sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);sc.step(opt);sc.update();opt.zero_grad(set_to_none=True)
        model.eval();pp=[];yy=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for x,y in data[1]:pp+=model(x[None].cuda()).float().sigmoid().cpu().tolist();yy.append(y)
        tn,fp,fn,tp=confusion_matrix(yy,np.asarray(pp)>=.5,labels=[0,1]).ravel()
        rec=dict(epoch=e+1,auroc=float(roc_auc_score(yy,pp)),accuracy=float((tn+tp)/len(yy)),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)))
        hist.append(rec);print(name,rec,flush=True)
        report['elbow'][name]={'init':init,'full_finetune':full_finetune,'spatial':spatial,'history':hist,'best':max(hist,key=lambda x:x['auroc'])};save()
    del model,opt,sc,data;gc.collect();torch.cuda.empty_cache()
def trial(fn,name,*args,**kw):
    try:fn(name,*args,**kw)
    except Exception as e:
        report.setdefault('errors',{})[name]=repr(e);save();print(name,'FAILED',repr(e),flush=True);gc.collect();torch.cuda.empty_cache()
try:
    # Fixed matched budgets. A second 384 baseline isolates resolution effects.
    for cfg in [('baseline_256','legacy',256,6),('V5-E_end_to_end','combined',256,6),('baseline_384','legacy',384,6),('V5-F_high_resolution','combined',384,6),('V5-G_residual_init','residual',384,6),('V5-C_boundary_384','boundary',384,6)]:
        trial(run_seg,*cfg)
    candidates=[(n,r) for n,r in report['segmentation'].items() if n.startswith('V5') and not r['overfit_only'] and len(r['history'])==6]
    if candidates:
        name,r=max(candidates,key=lambda x:x[1]['best']['dice'])
        report['selected_for_stability']=name;save()
        trial(run_seg,'V5-H_second_seed_longer',r['kind'],r['size'],10,73)
        trial(run_seg,'V5-H_8image_capacity',r['kind'],r['size'],16,73,True)
    # Matched wrist vs elbow-detector initialization; no Ortho-trained checkpoint leakage.
    for cfg in [('elbow_baseline_wrist','wrist',False,False),('elbow_V4-A_detector_init','elbow_detector',False,False),('elbow_V4-B_full_finetune','elbow_detector',True,False),('elbow_V4-C_multiscale_pool','elbow_detector',True,True)]:
        trial(run_elbow,*cfg)
    report['status']='completed_with_errors' if report.get('errors') else 'completed'
    save();print('ROUND 2 FINISHED; weights and features RAM-only',flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);save();raise
