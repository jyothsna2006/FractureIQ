"""Negative-supervision correction: hard pixel loss, balanced negative exposure, hand-flag-only classifier gate."""
from pathlib import Path
p=Path(__file__).with_name('run_negative_control_pilot.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.index('    def fit(name,extra,sd=42):')].replace("'negative_control_pilot.tmp'","'negative_control_corrected.tmp'").replace("'negative_control_pilot.json'","'negative_control_corrected.json'")
tail=r'''
    previous=json.loads((D/'negative_control_pilot.json').read_text())
    assert previous['status']=='completed' and report['split']==previous['split']
    manifest={r['source_image']:r for r in (json.loads(x) for x in (project/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines())}
    train_hand=[bool(manifest[n]['hand']) for n in ids];dev_hand=[bool(manifest[n]['hand']) for n in dev]
    assert sum(train_hand)>0 and sum(dev_hand)>0
    report['policy']={'steps':768,'seed':42,'positive_batch':2,'negative_batch_each_step':2,'negative_weight':1.0,'hard_pixel_weight':.5,'classification_weight':.25,'gate_thresholds':[.25,.5],'gate_scope':'known hand-flagged images only, other anatomies ungated','positive_gate_sensitivity_min':.95,'minimum_negative_area_rate_reduction':.10,'maximum_positive_dice_loss':.02,'selection_dev_only':True,'positive_train_hand':sum(train_hand),'positive_dev_hand':sum(dev_hand),'negative_dev':len(nv),'comparison':'original baseline same cohort/positive draws and step budget; extra negative compute; no independent patient claims'};save()
    class Joint(Net):
        def __init__(self):
            super().__init__()
            self.presence=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64),nn.GELU(),nn.Linear(64,1))
        def forward(self,x):
            h=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
            p,l=self.head(h,x)
            if self.residual:p=p+self.legacy(h,x)[0]
            return p,l,self.presence(h[-1].mean((2,3)))[:,0]
    def aug(data,idx,r):
        rows=[]
        for i in idx:
            x,y,v=data[i]
            if r.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            rows.append((x,y,v))
        return batch_data(rows,list(range(len(rows))))
    def hard_loss(p,v):
        b=F.softplus(p.float());loss=[]
        for pp,vv in zip(b,v):
            z=pp[vv.bool()]
            k=max(1,int(z.numel()*.01))
            loss.append(z.mean()+.5*z.topk(k).values.mean())
        return torch.stack(loss).mean()
    @torch.no_grad()
    def evaluate_joint(model):
        model.eval();pd=[];nd=[];pp=[];npres=[];pr=[];nr=[]
        for data,is_positive in [(va,True),(nv,False)]:
            for j in range(0,len(data),2):
                x,y,v=batch_data(data,list(range(j,min(j+2,len(data)))))
                with torch.autocast('cuda',dtype=torch.float16):p,l,c=model(x)
                a=(p.float().sigmoid()>=.5)&v.bool();b=y.bool()&v.bool()
                area=(a.sum((1,2))/v.sum((1,2)).clamp_min(1)).cpu().tolist()
                cs=c.float().sigmoid().cpu().tolist()
                if is_positive:
                    ds=(2*(a&b).sum((1,2))/(a.sum((1,2))+b.sum((1,2))).clamp_min(1)).cpu().tolist()
                    pd+=ds;pp+=cs;pr+=area
                else:nd+=area;npres+=cs
        result={}
        for name,t in [('ungated',None),('gate_025',.25),('gate_050',.5)]:
            keep=[True if t is None or not hand else c>=t for c,hand in zip(pp,dev_hand)]
            negkeep=[True if t is None else c>=t for c in npres]
            ds=[d if k else 0. for d,k in zip(pd,keep)]
            ar=[v if k else 0. for v,k in zip(nd,negkeep)]
            result[name]={'positive_dice':float(np.mean(ds)),'hand_positive_dice':float(np.mean([d for d,h in zip(ds,dev_hand) if h])),'hand_gate_sensitivity':float(np.mean([k for k,h in zip(keep,dev_hand) if h])),'negative_any_positive_rate':float(np.mean([a>0 for a in ar])),'negative_area_ge_0_001_rate':float(np.mean([a>=.001 for a in ar])),'negative_mean_foreground_fraction':float(np.mean(ar)),'negative_classifier_reject_rate':float(np.mean([not k for k in negkeep]))}
        result['classifier_scores']={'hand_positive': [c for c,h in zip(pp,dev_hand) if h],'negative':npres}
        return result
    seed(42);rng=random.Random(42);nrng=random.Random(1042)
    model=Joint().cuda()
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;skips=0
    for step in range(1,769):
        if pos>=len(order):order=list(range(len(tr)));rng.shuffle(order);pos=0
        ix=order[pos:pos+2];pos+=2;x,y,v=aug(tr,ix,rng)
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            p,l,c=model(x);loss=objective(p,y,v,l,'old')
            hand=torch.tensor([train_hand[i] for i in ix],device='cuda',dtype=torch.bool)
            if hand.any():loss=loss+.25*F.softplus(-c[hand].float()).mean()
        assert torch.isfinite(loss);sc.scale(loss).backward()
        x,y,v=aug(nt,nrng.sample(range(len(nt)),2),nrng)
        with torch.autocast('cuda',dtype=torch.float16):
            p,l,c=model(x)
            lossn=hard_loss(p,v)+.15*F.softplus(l.float()).mean()+.25*F.softplus(c.float()).mean()
        assert torch.isfinite(lossn);sc.scale(lossn).backward()
        scale=sc.get_scale();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
        if step%256==0:
            rec={'step':step,'recipes':evaluate_joint(model),'amp_skips':skips,'peak_mib':torch.cuda.max_memory_allocated()/2**20};hist.append(rec)
            report['trials']['strong_negative_joint']={'history':hist,'final':rec};save()
            print('STRONG NEGATIVE',step,{k:v for k,v in rec['recipes'].items() if k!='classifier_scores'},flush=True)
    a=previous['trials']['positive_only']['final'];base=a['positive']['dice'];neg=a['negative']['area_ge_0_001_rate']
    comp={}
    for k,m in hist[-1]['recipes'].items():
        if k=='classifier_scores':continue
        gain=m['positive_dice']-base;reduction=neg-m['negative_area_ge_0_001_rate']
        comp[k]={'dice_delta':gain,'negative_area_rate_reduction':reduction,'passed':bool(gain>=-.02 and reduction>=.10 and m['hand_gate_sensitivity']>=.95)}
    report['comparison']=comp
    report['decision']='repeat and confirm before integration' if any(v['passed'] for v in comp.values()) else 'no qualified negative suppression candidate'
    report['status']='completed';save()
    del model,opt,sc
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
'''
exec(compile(prefix+tail,str(p),'exec'))
