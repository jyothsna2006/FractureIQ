"""Matched DINOv2 feature/adaptation pilot. Local development only; no saved trained weights."""
from pathlib import Path
p=Path(__file__).with_name('run_teacher_student.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    scaling=')].replace("'teacher_student.tmp'","'dinov2_pilot.tmp'").replace("'teacher_student.json'","'dinov2_pilot.json'")
exec(compile(prefix,str(p),'exec'))
import shutil
from transformers import AutoModel
from huggingface_hub import HfApi
report={'status':'running','scope':'local selection development only; publisher validation/test and both confirmation sets excluded from training; no patient independence claim','trials':{},'errors':{},'gate':{'gain':.05,'minimum_dice':.45,'two_seed_repeat':True}}
save()
CACHE=D/'temporary_dinov2_pilot_cache'
class LowRank(nn.Module):
    def __init__(self,base,r=8):
        super().__init__();self.base=base;self.a=nn.Linear(base.in_features,r,bias=False);self.b=nn.Linear(r,base.out_features,bias=False);self.scale=2.
        nn.init.normal_(self.a.weight,std=.02);nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.base(x)+self.b(self.a(x))*self.scale
class DetailHead(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.proj=nn.ModuleList([nn.Conv2d(c,24,1) for c in channels])
        self.fuse=Block(96,32)
        self.raw4=nn.Sequential(nn.Conv2d(3,16,5,4,2),nn.GELU())
        self.dec4=Block(48,24)
        self.loc=nn.Conv2d(24,1,1)
        self.raw2=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.GELU())
        self.dec2=Block(36,16)
        self.out=nn.Sequential(nn.Conv2d(19,12,3,padding=1),nn.GELU(),nn.Conv2d(12,1,1))
    def forward(self,fs,x):
        z=[F.interpolate(p(f),size=(32,32),mode='bilinear',align_corners=False) for p,f in zip(self.proj,fs)]
        z=self.fuse(torch.cat(z,1));r=self.raw4(x);z=self.dec4(torch.cat([up(z,r),r],1));l=self.loc(z)[:,0];z=z*(.5+l.sigmoid()[:,None])
        r=self.raw2(x);z=self.dec2(torch.cat([up(z,r),r],1));return self.out(torch.cat([up(z,x),x],1))[:,0],l
class Alternative(nn.Module):
    def __init__(self,mode,revision):
        super().__init__();self.mode=mode;self.adapters=[]
        if mode=='mit_frozen':
            m=FractureModel(pretrained=False);m.load_state_dict(wrist['model']);self.encoder=m.encoder
            self.head=DetailHead([32,64,160,256])
        else:
            self.encoder=AutoModel.from_pretrained('facebook/dinov2-base',revision=revision,cache_dir=str(CACHE),trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float16,attn_implementation='sdpa')
            self.head=DetailHead([self.encoder.config.hidden_size]*4)
        for par in self.encoder.parameters():par.requires_grad_(False)
        if mode=='dino_lora':
            for name,mod in list(self.encoder.named_modules()):
                if not isinstance(mod,nn.Linear):continue
                if name.rsplit('.',1)[-1] not in ('query','value','q_proj','v_proj'):continue
                parts=name.split('.')
                layer=next((int(parts[i+1]) for i,v in enumerate(parts[:-1]) if v in ('layer','layers') and parts[i+1].isdigit()),-1)
                if layer<self.encoder.config.num_hidden_layers-4:continue
                owner=self.encoder.get_submodule(name.rsplit('.',1)[0]);setattr(owner,name.rsplit('.',1)[-1],LowRank(mod));self.adapters.append(name)
            assert len(self.adapters)==8,self.adapters
        if mode=='dino_lastblock':
            # Fine-tune one entire final block; frozen earlier layers remain fp16.
            layer=self.encoder.encoder.layer[-1];layer.float()
            for p in layer.parameters():p.requires_grad_(True)
    def forward(self,x):
        self.encoder.eval()
        if self.mode=='mit_frozen':
            with torch.no_grad():fs=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        else:
            z=F.interpolate(x,size=(448,448),mode='bilinear',align_corners=False).half()
            if self.mode=='dino_frozen':
                with torch.no_grad():h=self.encoder(pixel_values=z,output_hidden_states=True).hidden_states
            else:h=self.encoder(pixel_values=z,output_hidden_states=True).hidden_states
            g=448//self.encoder.config.patch_size
            fs=[h[i][:,-g*g:,:].transpose(1,2).reshape(x.shape[0],-1,g,g) for i in [3,6,9,12]]
        return self.head(fs,x)
def fit(name,mode,sd,revision,updates=384):
    seed(sd);rng=random.Random(sd);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    net=(Net() if mode=='mit_reference' else Alternative(mode,revision)).cuda()
    trainable=[p for p in net.parameters() if p.requires_grad]
    enc=[p for p in net.encoder.parameters() if p.requires_grad]
    head=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('encoder.')]
    rates=1e-4 if mode=='dino_lora' else 2e-5
    opt=torch.optim.AdamW([{'params':enc,'lr':rates},{'params':head,'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;skips=0
    info={'seed':sd,'mode':mode,'trainable_params':sum(p.numel() for p in trainable),'encoder_trainable_params':sum(p.numel() for p in enc),'adapters':getattr(net,'adapters',[]),'history':hist}
    report['trials'][name]=info;save()
    for step in range(1,updates+1):
        net.train();opt.zero_grad(set_to_none=True)
        for micro in range(2):
            if pos>=len(order):order=list(range(len(clean)));rng.shuffle(order);pos=0
            x,y,v=batch(clean,[order[pos]]);pos+=1
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            with torch.autocast('cuda',dtype=torch.float16):p,l=net(x);loss=objective(p,y,v,l,'old')/2
            assert torch.isfinite(loss)
            sc.scale(loss).backward()
        scale=sc.get_scale();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(trainable,5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
        if step==1 or step%64==0:
            # Single-image eval avoids the ViT's larger memory peak.
            net.eval();ds=[];prec=[];recall=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                for x,y,v in dev:
                    x=x[None].cuda();y=y[None].cuda();v=v[None].cuda();pred=net(x)[0].float()
                    ds+=dice(pred,y,v);a=(pred.sigmoid()>=.5)&v.bool();b=y.bool()&v.bool();tp=(a&b).sum().item()
                    prec.append(tp/max(1,a.sum().item()));recall.append(tp/max(1,b.sum().item()))
            rec={'step':step,'dice':float(np.mean(ds)),'precision':float(np.mean(prec)),'recall':float(np.mean(recall)),'peak_mib':torch.cuda.max_memory_allocated()/2**20,'amp_skips':skips}
            hist.append(rec);info['best']=max(hist,key=lambda x:x['dice']);save();print(name,rec,flush=True)
    del net,opt,sc,trainable,enc,head;gc.collect();torch.cuda.empty_cache()
def safe(name,mode,sd,rev):
    try:fit(name,mode,sd,rev)
    except Exception as e:
        report['errors'][name]=repr(e);save();print('FAILED',name,repr(e),flush=True)
        gc.collect();torch.cuda.empty_cache()
try:
    sca=json.loads((ROOT/'equal_epoch_metrics.json').read_text())
    gen=json.loads((ROOT/'generalization_metrics.json').read_text())
    ens=json.loads((D/'teacher_ensemble.json').read_text())
    ids=sca['split']['train_nested']['128'];dev_ids=gen['split']['selection_dev'];reserved=set(gen['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert len(ids)==128 and len(dev_ids)==24 and not set(ids)&(set(dev_ids)|reserved)
    clean=stage(ids);dv=stage(dev_ids);dev=[unpack(x) for x in dv]
    revision=sca['encoder_probes']['DINOv2_base']['revision']
    assert isinstance(revision,str) and len(revision)==40
    report['split']={'train':ids,'dev':dev_ids,'excluded_confirmation_count':len(reserved)}
    report['pretrained']={'repository':'facebook/dinov2-base','revision':revision};report['budget']={'updates':384,'effective_batch':2,'microbatch':1,'input_dino':448,'output':512};save()
    for mode in ['mit_reference','mit_frozen','dino_frozen','dino_lora','dino_lastblock']:safe(mode+'_42',mode,42,revision)
    def best(mode,sd):
        n=mode+'_'+str(sd)
        if n in report['errors']:return None
        return report['trials'].get(n,{}).get('best',{}).get('dice')
    ref=best('mit_reference',42)
    vals={m:best(m,42) for m in ['mit_frozen','dino_frozen','dino_lora','dino_lastblock']}
    eligible=[m for m in ['dino_lora','dino_lastblock'] if vals[m] is not None and ref is not None and vals[m]>=.45 and vals[m]-ref>=.05]
    winner=max(eligible,key=lambda m:vals[m]) if eligible else None
    report['selection']={'reference':ref,'candidates':vals,'winner':winner};save()
    if winner:
        safe('mit_reference_73','mit_reference',73,revision);safe(winner+'_73',winner,73,revision)
        a,b=best('mit_reference',73),best(winner,73)
        report['repeat']={'reference':a,'candidate':b,'passed':bool(a is not None and b is not None and b>=.45 and b-a>=.05)}
    report['status']='completed_with_errors' if report['errors'] else 'completed'
    report['decision']='requires untouched confirmation before Kaggle' if report.get('repeat',{}).get('passed') else 'no qualified DINO adaptation candidate yet';save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:
    gc.collect();torch.cuda.empty_cache()
    if CACHE.exists():shutil.rmtree(CACHE,ignore_errors=True)
