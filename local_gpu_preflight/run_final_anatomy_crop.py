"""Final bounded segmentation experiment. Native-resolution anatomy crop vs full-image baseline; no protected inference."""
from pathlib import Path
p=Path(__file__).with_name('run_negative_control_pilot.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.index('    def fit(name,extra,sd=42):')].replace("'negative_control_pilot.tmp'","'final_anatomy_crop.tmp'").replace("'negative_control_pilot.json'","'final_anatomy_crop.json'")
tail=r'''
    previous=json.loads((D/'negative_control_pilot.json').read_text())
    corrected=json.loads((D/'flexray_anatomy_corrected.json').read_text())
    assert report['split']==previous['split'] and corrected['status']=='completed'
    manifest={r['source_image']:r for r in (json.loads(x) for x in (project/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines())}
    report['protocol']={'arms':['matched_full','native_anatomy_crop'],'seed':42,'steps_each':768,'positive_batch':2,'positive_supervision_only':True,'inference':['full','crop','fixed_50_50_fusion'],'selection':'fixed final step; maximum of crop/fusion predeclared','dice_gain_required':.05,'negative_area_false_positive_increase_max':.02,'hand_region_only':True,'min_dev_fracture_coverage':.95,'min_median_hand_magnification':1.15,'qualification':'screen only; repeat seed and separate holdout necessary before replacing V4','stop_if_failed':'retain V4 as primary development candidate, no clinical clearance'};save()
    import cv2,onnxruntime as ort
    modelpath=D/'flexray_anatomy_model'/corrected['onnx_file']
    assert hashlib.file_digest(modelpath.open('rb'),'sha256').hexdigest()==corrected['sha256']
    schema=json.loads((D/'flexray_anatomy_model/members/flux0375/label_schema.json').read_text())
    channels=[schema['label_names'].index(n) for n in ['humeri','radii','ulnae','carpals','metacarpals','phalanges']]
    optso=ort.SessionOptions();optso.intra_op_num_threads=2;optso.inter_op_num_threads=1
    sess=ort.InferenceSession(str(modelpath),sess_options=optso,providers=['CPUExecutionProvider']);inputname=sess.get_inputs()[0].name
    def choose_box(im,hand):
        w,h=im.size
        if not hand:return (0,0,w,h),False
        x=np.asarray(im.convert('L'),dtype=np.float32);lo,hi=np.percentile(x,[.5,99.5]);x=np.clip((x-lo)/max(hi-lo,1e-8),0,1)
        side=max(h,w);a,b=(side-w)//2,(side-h)//2;pad=np.zeros((side,side),np.float32);pad[b:b+h,a:a+w]=x
        inp=cv2.resize(pad,(256,256),interpolation=cv2.INTER_LINEAR)
        z=sess.run(None,{inputname:inp[None,None]})[0].astype(np.float32)
        assert z.shape==(1,61,256,256) and np.isfinite(z).all() and z.min()>=-1e-4 and z.max()<=1.0001
        u=cv2.resize(z[0,channels].max(0),(side,side),interpolation=cv2.INTER_LINEAR)[b:b+h,a:a+w]>=.5
        # Suppress tiny isolated components; deterministic image-only bounding box.
        n,lab,stats,_=cv2.connectedComponentsWithStats(u.astype(np.uint8),8)
        keep=np.zeros(n,bool)
        if n>1:keep[1:]=stats[1:,cv2.CC_STAT_AREA]>=max(16,int(.0005*w*h))
        u=keep[lab];ys,xs=np.where(u)
        if len(xs)<.005*w*h or len(xs)>.95*w*h:return (0,0,w,h),False
        x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
        dx=max(4,round(.10*(x1-x0)));dy=max(4,round(.10*(y1-y0)))
        box=(max(0,int(x0-dx)),max(0,int(y0-dy)),min(w,int(x1+dx)),min(h,int(y1+dy)))
        if max(box[2]-box[0],box[3]-box[1])>=.98*side:return (0,0,w,h),False
        return box,True
    def letter_any(im,mask):
        w,h=im.size;scale=min(SIZE/w,SIZE/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(SIZE-nw)//2,(SIZE-nh)//2
        xx=Image.new('L',(SIZE,SIZE));xx.paste(im.convert('L').resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
        yy=Image.new('L',(SIZE,SIZE));yy.paste(mask.resize((nw,nh),Image.Resampling.NEAREST),(a,b))
        x=torch.from_numpy(np.array(xx,dtype=np.float32)/255).repeat(3,1,1);x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        y=torch.from_numpy((np.array(yy)>0).astype(np.float32));v=torch.zeros_like(y);v[b:b+nh,a:a+nw]=1
        return (x,y,v),(a,b,nw,nh)
    def make(im,mask,hand):
        box,active=choose_box(im,hand);crop=im.crop(box);m=mask.crop(box)
        item,geo=letter_any(crop,m)
        w,h=im.size;coverage=float(np.count_nonzero(np.asarray(m))/max(1,np.count_nonzero(np.asarray(mask))))
        gain=max(w,h)/max(crop.size)
        return item,{'box':box,'native_size':(w,h),'crop_letterbox':geo,'active':active,'coverage':coverage,'magnification':gain,'hand':hand}
    def stage_pos(names,tag):
        data=[];meta=[]
        for j in range(0,len(names),4):
            for name,im,mask in native_images(names[j:j+4]):
                item,info=make(im,mask,bool(manifest[name]['hand']));data.append(item);meta.append(info)
            if len(data)%32==0:print('CROPS',tag,len(data),'/',len(names),flush=True)
        return data,meta
    ct,mt=stage_pos(ids,'train');cv,mv=stage_pos(dev,'dev')
    cn=[];mn=[]
    with zipfile.ZipFile(archive) as z:
        for name in neg_dev:
            im=Image.open(io.BytesIO(z.read(negative_names[name]))).convert('L')
            item,info=make(im,Image.new('L',im.size),True);cn.append(item);mn.append(info)
    del sess;gc.collect()
    hand_dev=[m for m in mv if m['hand']]
    report['crop_audit']={'train_positive':len(ct),'dev_positive':len(cv),'dev_negative':len(cn),'hand_train_active':sum(m['active'] for m in mt),'hand_dev_active':sum(m['active'] for m in mv),'dev_hand_cases':len(hand_dev),'dev_hand_mean_coverage':float(np.mean([m['coverage'] for m in hand_dev])),'dev_hand_min_coverage':float(min(m['coverage'] for m in hand_dev)),'dev_hand_median_magnification':float(np.median([m['magnification'] for m in hand_dev])),'train_empty_crops':sum(int(t[1].sum()==0) for t in ct),'no_mask_used_for_crop_selection':True};save()
    print('CROP AUDIT',report['crop_audit'],flush=True)
    # No training if the native image crop cannot meet its geometric prerequisite.
    if report['crop_audit']['dev_hand_mean_coverage']<.95 or report['crop_audit']['dev_hand_median_magnification']<1.15:
        report.update(status='completed',passed=False,decision='crop geometry gate failed; stop segmentation research and retain V4');save()
    else:
        def aug(data,idx,r):
            rows=[]
            for i in idx:
                x,y,v=data[i]
                if r.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
                rows.append((x,y,v))
            return batch_data(rows,list(range(len(rows))))
        @torch.no_grad()
        def predict(model,data):
            model.eval();out=[]
            for j in range(0,len(data),2):
                x,y,v=batch_data(data,list(range(j,min(j+2,len(data)))))
                with torch.autocast('cuda',dtype=torch.float16):p,l=model(x)
                out.extend((p.float().sigmoid()*v).cpu().numpy())
            return out
        def restore(pred,meta,item):
            x0,y0,x1,y1=meta['box'];w,h=meta['native_size'];a,b,nw,nh=meta['crop_letterbox']
            # Restore into native image geometry and then exact full-image valid region.
            crop=cv2.resize(pred[b:b+nh,a:a+nw],(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
            native=np.zeros((h,w),np.float32);native[y0:y1,x0:x1]=crop
            v=item[2].numpy().astype(bool);ys,xs=np.where(v);q=np.zeros((SIZE,SIZE),np.float32)
            q[ys.min():ys.max()+1,xs.min():xs.max()+1]=cv2.resize(native,(xs.max()-xs.min()+1,ys.max()-ys.min()+1),interpolation=cv2.INTER_LINEAR)
            return q
        def metrics(pr,ne):
            ds=[];areas=[];rec=[]
            for p,(x,y,v) in zip(pr,va):
                a=(p>=.5)&v.numpy().astype(bool);b=y.numpy().astype(bool);tp=(a&b).sum();ds.append(float(2*tp/max(1,a.sum()+b.sum())));rec.append(float(tp/max(1,b.sum())))
            for p,(x,y,v) in zip(ne,nv):
                valid=v.numpy().astype(bool);areas.append(float(((p>=.5)&valid).sum()/max(1,valid.sum())))
            return {'dice':float(np.mean(ds)),'hand_dice':float(np.mean([d for d,m in zip(ds,mv) if m['hand']])),'recall':float(np.mean(rec)),'zero_dice_count':sum(d==0 for d in ds),'negative_area_ge_0_001_rate':float(np.mean([a>=.001 for a in areas]))}
        def fit(name,data,valid,negative):
            seed(42);rng=random.Random(42);model=Net().cuda()
            opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
            sc=torch.amp.GradScaler('cuda');order=[];pos=0;skips=0
            for step in range(1,769):
                if pos>=len(order):order=list(range(len(data)));rng.shuffle(order);pos=0
                ix=order[pos:pos+2];pos+=2;x,y,v=aug(data,ix,rng)
                model.train();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):p,l=model(x);loss=objective(p,y,v,l,'old')
                assert torch.isfinite(loss);sc.scale(loss).backward();scale=sc.get_scale();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
                if step%256==0:
                    report['trials'][name]={'steps':step,'amp_skips':skips,'peak_mib':torch.cuda.max_memory_allocated()/2**20};save();print(name,step,flush=True)
            pr,ne=predict(model,valid),predict(model,negative)
            del model,opt,sc;gc.collect();torch.cuda.empty_cache();return pr,ne
        fp,fn=fit('matched_full',tr,va,nv)
        full=metrics(fp,fn);report['full_metrics']=full;save();print('FULL',full,flush=True)
        rp,rn=fit('native_anatomy_crop',ct,cv,cn)
        rp=[restore(p,m,v) for p,m,v in zip(rp,mv,va)];rn=[restore(p,m,v) for p,m,v in zip(rn,mn,nv)]
        # Non-hand positives are never routed through a hand anatomy refinement.
        rp=[p if m['active'] else f for p,m,f in zip(rp,mv,fp)];rn=[p if m['active'] else f for p,m,f in zip(rn,mn,fn)]
        results={'crop':metrics(rp,rn),'fusion':metrics([.5*a+.5*b for a,b in zip(fp,rp)],[.5*a+.5*b for a,b in zip(fn,rn)])}
        report['results']=results;comp={}
        for k,m in results.items():
            g=m['dice']-full['dice'];f=m['negative_area_ge_0_001_rate']-full['negative_area_ge_0_001_rate']
            comp[k]={'dice_gain':g,'negative_rate_increase':f,'passed':bool(g>=.05 and f<=.02)}
        passed=any(v['passed'] for v in comp.values())
        report.update(status='completed',comparison=comp,passed=passed,decision='repeat qualified crop before replacing V4' if passed else 'final crop pilot failed; stop segmentation research and retain V4');save()
        print('FINAL',report['decision'],comp,flush=True)
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
'''
exec(compile(prefix+tail,str(p),'exec'))
