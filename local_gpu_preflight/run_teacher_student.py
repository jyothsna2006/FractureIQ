"""Confidence-filtered teacher/student pilot. Training-only candidate sources; never open reserve/test for evaluation."""
from pathlib import Path
p=Path(__file__).with_name('run_root_cause_gpu.py')
s=p.read_text(encoding='utf-8')
exec(compile(s[:s.rindex('\ntry:\n    native=native_images')].replace('\nsave()\ndef seed(v):','\ndef seed(v):',1),str(p),'exec'))
D=PROJECT/'segmentation_data_expansion'
report={'status':'running','scope':'local development feasibility only; box-prompted pseudo-labels; no clinical or independent validation claim','teacher':{},'student':{},'gate':{'min_selected_dice':.65,'min_coverage':1/3,'min_gain_over_box':.03,'min_external_pseudo_count':24,'student_gain':.05,'repeat_required':True}}
def save():
    q=D/'teacher_student.tmp';q.write_text(json.dumps(report,indent=2));q.replace(D/'teacher_student.json')
save()
# Compact CPU staging; tensors reconstructed only per batch.
def pack(im,mask):
    w,h=im.size;scale=min(SIZE/w,SIZE/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(SIZE-nw)//2,(SIZE-nh)//2
    x=Image.new('L',(SIZE,SIZE));x.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
    y=Image.new('L',(SIZE,SIZE));y.paste(mask.resize((nw,nh),Image.Resampling.NEAREST),(a,b))
    v=np.zeros((SIZE,SIZE),dtype=np.uint8);v[b:b+nh,a:a+nw]=1
    return np.asarray(x).copy(),(np.asarray(y)>0).astype(np.uint8),v
def unpack(item):
    x,y,v=item
    x=torch.from_numpy(x.astype(np.float32)/255).repeat(3,1,1)
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    return x,torch.from_numpy(y.astype(np.float32)),torch.from_numpy(v.astype(np.float32))
def batch(items,idx):return batch_data([unpack(items[i]) for i in idx],list(range(len(idx))))
def stage(ids):
    result=[]
    for j in range(0,len(ids),4):
        result += [pack(im,m) for _,im,m in native_images(ids[j:j+4])]
    assert all(y.any() for _,y,_ in result)
    return result
def rect(y):
    ys,xs=np.where(y)
    b=np.zeros_like(y);b[ys.min():ys.max()+1,xs.min():xs.max()+1]=1
    return b
def dice_np(a,b):
    a=a.astype(bool);b=b.astype(bool)
    return float(2*(a&b).sum()/max(1,a.sum()+b.sum()))
def state_cpu(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
def train(net,name,sd,clean,dev,steps,pseudo=None,pseudo_steps=0):
    rng=random.Random(sd);rweak=random.Random(sd+9000);torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in net.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
    sc=torch.amp.GradScaler('cuda');hist=[];skips=0;cs=0;ps=0;order=[];pos=0
    # Fixed schedule: same clean sample order for all branches; weak steps interleaved.
    for step in range(1,steps+pseudo_steps+1):
        is_pseudo=pseudo is not None and ps<pseudo_steps and step%4==0
        if is_pseudo:
            x,y,v=batch(pseudo,rweak.sample(range(len(pseudo)),2));ps+=1
            if rweak.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        else:
            if pos>=len(order):order=list(range(len(clean)));rng.shuffle(order);pos=0
            ix=order[pos:pos+2];pos+=2
            x,y,v=batch(clean,ix);cs+=1
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
        net.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            p,l=net(x)
            if is_pseudo:
                # v excludes uncertain pixels; no uncertain pseudo negatives.
                b=F.binary_cross_entropy_with_logits(p.float(),y,reduction='none')
                posw=y*v;negw=(1-y)*v
                loss=.25*(.5*(b*posw).sum()/posw.sum().clamp_min(1)+.5*(b*negw).sum()/negw.sum().clamp_min(1))
            else:loss=objective(p,y,v,l,'old')
        assert torch.isfinite(loss)
        scale=sc.get_scale();sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
        if step%128==0 or step==steps+pseudo_steps:
            rec=evaluate(net,dev);rec.update(step=step,clean_steps=cs,pseudo_steps=ps,amp_skips=skips,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            hist.append(rec)
            target=report['teacher'] if name=='teacher' else report['student'];target[name]={'history':hist};save()
            print(name,'step',step,'clean',cs,'pseudo',ps,'Dice',rec['dice'],flush=True)
    assert cs==steps and ps==pseudo_steps,(cs,ps,steps,pseudo_steps)
    del opt,sc;gc.collect();torch.cuda.empty_cache()
    return hist
@torch.no_grad()
def predict(net,item,box):
    net.eval();x,_,v=unpack(item);x=x[None].cuda()
    with torch.autocast('cuda',dtype=torch.float16):
        a=net(x)[0].float().sigmoid()[0].cpu().numpy()
        b=net(x.flip(-1))[0].float().sigmoid()[0].flip(-1).cpu().numpy()
        c=net(x*1.05+.05)[0].float().sigmoid()[0].cpu().numpy()
    valid=v.numpy().astype(bool);box=box.astype(bool)&valid
    mean=(a+b+c)/3
    pred=(mean>=.5)&valid
    agreement=min(dice_np((a>=.5)&valid,(b>=.5)&valid),dice_np((a>=.5)&valid,(c>=.5)&valid))
    inside=float((pred&box).sum()/max(1,pred.sum()))
    fg=(np.minimum(np.minimum(a,b),c)>=.8)&box
    conf=float(mean[pred].mean()) if pred.any() else 0.
    ratio=float(fg.sum()/max(1,box.sum()))
    # Conservative positive pixels, high-confidence negative pixels outside box only.
    bg=(np.maximum(np.maximum(a,b),c)<=.1)&valid&~box
    accepted=bool(agreement>=.70 and inside>=.85 and conf>=.80 and .08<=ratio<=.95 and fg.sum()>=16 and bg.sum()>=64)
    pseudo=(item[0],fg.astype(np.uint8),(fg|bg).astype(np.uint8))
    return pseudo,{'accepted':accepted,'agreement':agreement,'inside_box':inside,'confidence':conf,'positive_box_fraction':ratio,'pseudo_pixels':int(fg.sum())}
try:
    scaling=json.loads((ROOT/'equal_epoch_metrics.json').read_text())
    general=json.loads((ROOT/'generalization_metrics.json').read_text())
    ids=scaling['split']['train_nested']['256'];dev_ids=general['split']['selection_dev'];reserve=general['split']['reserved_dev']
    assert len(ids)==256 and len(dev_ids)==24 and not set(ids)&(set(dev_ids)|set(reserve))
    clean=stage(ids);dv=stage(dev_ids);dev=[unpack(x) for x in dv]
    report['split']={'train':len(clean),'selection_dev':len(dev),'excluded_reserve_count':len(reserve),'train_ids':ids,'dev_ids':dev_ids}
    save()
    seed(42);net=Net().cuda()
    # Fixed locally tested 20 epochs, no best-checkpoint selection on pseudo-label calibration cohort.
    hist=train(net,'teacher',42,clean,dev,2560)
    start=state_cpu(net)
    checks=[]
    for name,item in zip(dev_ids,dv):
        box=rect(item[1]);pseudo,quality=predict(net,item,box)
        quality.update(id=name,dice=dice_np(pseudo[1],item[1]),box_dice=dice_np(box,item[1]))
        checks.append(quality)
    passed=[r for r in checks if r['accepted']]
    d=float(np.mean([x['dice'] for x in passed])) if passed else None
    bd=float(np.mean([x['box_dice'] for x in passed])) if passed else None
    gate=len(passed)>=8 and d>=.65 and d-bd>=.03 if passed else False
    report['calibration']={'rows':checks,'selected':len(passed),'total':len(checks),'coverage':len(passed)/len(checks),'selected_pseudo_dice':d,'selected_box_dice':bd,'passed':bool(gate),'oracle_box':True}
    save();print('CALIBRATION', {k:v for k,v in report['calibration'].items() if k!='rows'},flush=True)
    if gate:
        rows=[json.loads(x) for x in (D/'weak_train_candidates.jsonl').read_text().splitlines() if x.strip()]
        rows=[r for r in rows if r['region'] in ('elbow','forearm')];assert len(rows)==87
        accepted=[];quality_rows=[]
        for r in rows:
            with zipfile.ZipFile(D/r['source']) as z:im=Image.open(io.BytesIO(z.read(r['member']))).convert('L')
            w,h=im.size;mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
            for q in r['polygons']:
                xs=q[::2];ys=q[1::2];draw.rectangle((min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h),fill=255)
            item=pack(im,mask);ps,q=predict(net,item,item[1]);q.update(member=r['member'],region=r['region']);quality_rows.append(q)
            if q['accepted']:accepted.append(ps)
        report['external']={'total':len(rows),'accepted':len(accepted),'quality':quality_rows,'no_wrist_candidates':True,'not_expert_verified':True};save()
        del net;gc.collect();torch.cuda.empty_cache()
        if len(accepted)>=24:
            def run(sd):
                for name,steps,ps in [('clean384',384,0),('clean512',512,0),('pseudo128_clean384',384,128)]:
                    seed(sd);student=Net().cuda();student.load_state_dict(start)
                    train(student,name+'_'+str(sd),sd,clean,dev,steps,accepted if ps else None,ps)
                    del student;gc.collect();torch.cuda.empty_cache()
                vals={name:report['student'][name+'_'+str(sd)]['history'][-1]['dice'] for name in ['clean384','clean512','pseudo128_clean384']}
                vals['gain']=vals['pseudo128_clean384']-max(vals['clean384'],vals['clean512']);vals['passed']=vals['gain']>=.05
                return vals
            report['comparison']=run(42);save()
            if report['comparison']['passed']:report['repeat']=run(73);save()
    report['status']='completed'
    report['decision']='candidate requires independent reserve confirmation, regional domain verification and provenance review' if report.get('repeat',{}).get('passed') else 'no qualified pseudo-label recipe; no Kaggle submission'
    save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
