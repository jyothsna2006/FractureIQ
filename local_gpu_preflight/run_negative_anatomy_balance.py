"""Intermediate negative weights and soft anatomical guidance; development only."""
from pathlib import Path
p=Path(__file__).with_name('run_negative_control_pilot.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.index('    def fit(name,extra,sd=42):')].replace("'negative_control_pilot.tmp'","'negative_anatomy_balance.tmp'").replace("'negative_control_pilot.json'","'negative_anatomy_balance.json'")
tail=r'''
    previous=json.loads((D/'negative_control_pilot.json').read_text())
    corrected=json.loads((D/'flexray_anatomy_corrected.json').read_text())
    assert report['split']==previous['split'] and corrected['status']=='completed'
    manifest={r['source_image']:r for r in (json.loads(x) for x in (project/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines())}
    hand=[bool(manifest[n]['hand']) for n in dev]
    report['policy']={'negative_weights':[.5,.65],'negative_batch':2,'negative_frequency':'every step','hard_pixel_weight':.5,'classifier_gate':False,'steps_per_arm':768,'seed':42,'positive_draws_matched':True,'anatomy':'inference-only soft attenuation, known hand-flag cases; 8-pixel dilation at 512; no hard exclusion','outside_attenuation':[.75,.5],'gate_min_negative_area_rate_reduction':.10,'gate_max_positive_dice_loss':.02,'fixed_final_step':768,'repeat_and_reserved_confirmation_required':True};save()
    import onnxruntime as ort
    import cv2
    modelpath=D/'flexray_anatomy_model'/corrected['onnx_file']
    assert hashlib.file_digest(modelpath.open('rb'),'sha256').hexdigest()==corrected['sha256']
    schema=json.loads((D/'flexray_anatomy_model/members/flux0375/label_schema.json').read_text())
    channels=[schema['label_names'].index(n) for n in ['humeri','radii','ulnae','carpals','metacarpals','phalanges']]
    optso=ort.SessionOptions();optso.intra_op_num_threads=2;optso.inter_op_num_threads=1
    sess=ort.InferenceSession(str(modelpath),sess_options=optso,providers=['CPUExecutionProvider'])
    inputname=sess.get_inputs()[0].name
    def anatomical_map(im,item):
        x=np.asarray(im.convert('L'),dtype=np.float32);lo,hi=np.percentile(x,[.5,99.5]);x=np.clip((x-lo)/max(hi-lo,1e-8),0,1)
        h,w=x.shape;side=max(h,w);a,b=(side-w)//2,(side-h)//2;pad=np.zeros((side,side),np.float32);pad[b:b+h,a:a+w]=x
        inp=cv2.resize(pad,(256,256),interpolation=cv2.INTER_LINEAR)
        z=sess.run(None,{inputname:inp[None,None]})[0].astype(np.float32)
        assert z.shape==(1,61,256,256) and np.isfinite(z).all() and z.min()>=-1e-4 and z.max()<=1.0001
        # Restore exact original geometry, then letterbox into fracture model coordinates.
        u=z[0,channels].max(0);u=cv2.resize(u,(side,side),interpolation=cv2.INTER_LINEAR)[b:b+h,a:a+w]
        v=item[2].numpy().astype(bool);ys,xs=np.where(v);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
        prior=np.zeros((512,512),np.float32);prior[y0:y1,x0:x1]=cv2.resize(u,(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
        prior=cv2.dilate(prior,np.ones((17,17),np.uint8))
        # Never force attenuation on a missing or degenerate anatomy prediction.
        area=float(((prior>=.5)&v).sum()/v.sum())
        return (np.ones_like(prior),False,area) if area<.005 or area>.95 else (np.clip(prior,0,1),True,area)
    pospri=[];negpri=[];cov=[];areas=[]
    with zipfile.ZipFile(archive) as z:
        for i,(name,item,hflag) in enumerate(zip(dev,va,hand)):
            if not hflag:pospri.append(np.ones((512,512),np.float32));continue
            im=Image.open(io.BytesIO(z.read('FracAtlas/images/Fractured/'+name)))
            prior,valid,area=anatomical_map(im,item);pospri.append(prior)
            y=item[1].numpy().astype(bool);cov.append(float(((prior>=.5)&y).sum()/max(1,y.sum())))
            areas.append(area)
        for name,item in zip(neg_dev,nv):
            im=Image.open(io.BytesIO(z.read(negative_names[name])))
            prior,valid,area=anatomical_map(im,item);negpri.append(prior);areas.append(area)
            if len(negpri)%12==0:print('ANATOMY',len(negpri),'/',len(nv),flush=True)
    report['anatomy_audit']={'hand_positive_cases':sum(hand),'negative_cases':len(negpri),'mean_fracture_mask_coverage_at_prior_0_5':float(np.mean(cov)),'min_fracture_mask_coverage':float(min(cov)),'mean_prior_area':float(np.mean(areas)),'caveat':'development fracture coverage, not anatomical mask accuracy; fallback maps preserve predictions if anatomy missing'};save()
    print('ANATOMY AUDIT',report['anatomy_audit'],flush=True)
    del sess;gc.collect()
    def aug(data,idx,r):
        rows=[]
        for i in idx:
            x,y,v=data[i]
            if r.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            rows.append((x,y,v))
        return batch_data(rows,list(range(len(rows))))
    def hard_loss(p,v):
        b=F.softplus(p.float());ls=[]
        for pp,vv in zip(b,v):
            z=pp[vv.bool()];k=max(1,int(z.numel()*.01));ls.append(z.mean()+.5*z.topk(k).values.mean())
        return torch.stack(ls).mean()
    @torch.no_grad()
    def evaluate_all(model):
        model.eval();result={k:{'dice':[],'negative_areas':[]} for k in ['unguided','soft_075','soft_050']}
        for data,priors,positive in [(va,pospri,True),(nv,negpri,False)]:
            for j in range(0,len(data),2):
                idx=list(range(j,min(j+2,len(data))));x,y,v=batch_data(data,idx)
                with torch.autocast('cuda',dtype=torch.float16):p,l=model(x)
                pr=p.float().sigmoid();prior=torch.from_numpy(np.stack([priors[i] for i in idx])).cuda()
                for name,w in [('unguided',1.),('soft_075',.75),('soft_050',.5)]:
                    a=(pr*(w+(1-w)*prior)>=.5)&v.bool();b=y.bool()&v.bool()
                    if positive:result[name]['dice']+=(2*(a&b).sum((1,2))/(a.sum((1,2))+b.sum((1,2))).clamp_min(1)).cpu().tolist()
                    else:result[name]['negative_areas']+=(a.sum((1,2))/v.sum((1,2)).clamp_min(1)).cpu().tolist()
        return {k:{'positive_dice':float(np.mean(r['dice'])),'hand_positive_dice':float(np.mean([d for d,h in zip(r['dice'],hand) if h])),'positive_zero_dice_count':sum(d==0 for d in r['dice']),'negative_any_positive_rate':float(np.mean([a>0 for a in r['negative_areas']])),'negative_area_ge_0_001_rate':float(np.mean([a>=.001 for a in r['negative_areas']])),'negative_mean_foreground_fraction':float(np.mean(r['negative_areas']))} for k,r in result.items()}
    def fit_weight(weight):
        seed(42);rng=random.Random(42);nrng=random.Random(1042);model=Net().cuda()
        opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
        sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;skips=0;name='weight_'+str(weight)
        for step in range(1,769):
            if pos>=len(order):order=list(range(len(tr)));rng.shuffle(order);pos=0
            ix=order[pos:pos+2];pos+=2;x,y,v=aug(tr,ix,rng)
            model.train();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=model(x);loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss);sc.scale(loss).backward()
            x,y,v=aug(nt,nrng.sample(range(len(nt)),2),nrng)
            with torch.autocast('cuda',dtype=torch.float16):p,l=model(x);lossn=hard_loss(p,v)+.15*F.softplus(l.float()).mean()
            assert torch.isfinite(lossn);sc.scale(weight*lossn).backward()
            scale=sc.get_scale();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
            if step%256==0:
                rec={'step':step,'recipes':evaluate_all(model),'amp_skips':skips};hist.append(rec)
                report['trials'][name]={'history':hist,'final':rec};save();print(name,step,rec['recipes'],flush=True)
        del model,opt,sc;gc.collect();torch.cuda.empty_cache()
    for w in [.5,.65]:fit_weight(w)
    baseline=previous['trials']['positive_only']['final'];comp={}
    for arm,r in report['trials'].items():
        for recipe,m in r['final']['recipes'].items():
            gain=m['positive_dice']-baseline['positive']['dice'];red=baseline['negative']['area_ge_0_001_rate']-m['negative_area_ge_0_001_rate']
            comp[arm+'/'+recipe]={'dice_delta':gain,'negative_area_rate_reduction':red,'passed':bool(gain>=-.02 and red>=.10)}
    report['comparison']=comp;report['status']='completed';report['decision']='repeat qualified recipes before scale-up' if any(v['passed'] for v in comp.values()) else 'no qualified candidate; no automatic scale-up';save()
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
'''
exec(compile(prefix+tail,str(p),'exec'))
