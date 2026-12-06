"""Fixed-gate teacher ensemble and multi-scale pilot. No saved model weights."""
from pathlib import Path
p=Path(__file__).with_name('run_teacher_student.py')
s=p.read_text(encoding='utf-8')
prefix=s[:s.rindex('\ntry:\n    scaling=')].replace("'teacher_student.tmp'","'teacher_ensemble.tmp'").replace("'teacher_student.json'","'teacher_ensemble.json'")
exec(compile(prefix,str(p),'exec'))
report={'status':'running','scope':'development-only teacher ensemble and box-guided pseudo-label pilot; no publisher validation/test or reserved confirmation evaluation; patient independence unavailable','teacher':{},'student':{},'gate':{'min_selected_dice':.65,'min_coverage':1/3,'min_gain_over_box':.03,'min_external_pseudo_count':24,'student_gain':.05,'repeat_required':True}}
save()
def dh(r):
    with Image.open(PROJECT/'fracatlas_audit/seg_cohort'/r['image']) as im:
        z=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    return sum(int(v)<<i for i,v in enumerate((z[:,1:]>z[:,:-1]).ravel()))
@torch.no_grad()
def views(net,item,box):
    net.eval();x,_,v=unpack(item);x=x[None].cuda()
    result={}
    def forward(inp):
        with torch.autocast('cuda',dtype=torch.float16):
            return net(inp)[0].float().sigmoid()[0]
    def three(z):
        return [forward(z),forward(z.flip(-1)).flip(-1),forward(z*1.05+.05)]
    full=three(x)
    result['full512']=np.stack([q.cpu().numpy() for q in full])
    multi=[q.clone() for q in full]
    for size in [384,640]:
        xx=F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)
        for j,q in enumerate(three(xx)):
            multi[j]+=F.interpolate(q[None,None],size=(512,512),mode='bilinear',align_corners=False)[0,0]
    multi=[q/3 for q in multi]
    result['multiscale']=np.stack([q.cpu().numpy() for q in multi])
    ys,xs=np.where(box);side=min(512,max(128,round(3*max(xs.max()-xs.min()+1,ys.max()-ys.min()+1))))
    cx=(xs.min()+xs.max()+1)/2;cy=(ys.min()+ys.max()+1)/2
    a=max(0,min(512-side,round(cx-side/2)));b=max(0,min(512-side,round(cy-side/2)))
    xx=F.interpolate(x[:,:,b:b+side,a:a+side],size=(512,512),mode='bilinear',align_corners=False)
    cropped=[q.clone() for q in multi]
    for j,q in enumerate(three(xx)):
        qp=F.interpolate(q[None,None],size=(side,side),mode='bilinear',align_corners=False)[0,0]
        cropped[j][b:b+side,a:a+side]=.65*multi[j][b:b+side,a:a+side]+.35*qp
    result['cropblend']=np.stack([q.cpu().numpy() for q in cropped])
    return result
def quality(item,box,p):
    a,b,c=p;valid=item[2].astype(bool);box=box.astype(bool)&valid
    mean=(a+b+c)/3;pred=(mean>=.5)&valid
    agreement=min(dice_np((a>=.5)&valid,(b>=.5)&valid),dice_np((a>=.5)&valid,(c>=.5)&valid))
    inside=float((pred&box).sum()/max(1,pred.sum()));fg=(np.minimum(np.minimum(a,b),c)>=.8)&box
    conf=float(mean[pred].mean()) if pred.any() else 0.
    ratio=float(fg.sum()/max(1,box.sum()));bg=(np.maximum(np.maximum(a,b),c)<=.1)&valid&~box
    ok=bool(agreement>=.70 and inside>=.85 and conf>=.80 and .08<=ratio<=.95 and fg.sum()>=16 and bg.sum()>=64)
    return (item[0],fg.astype(np.uint8),(fg|bg).astype(np.uint8)),{'accepted':ok,'agreement':agreement,'inside_box':inside,'confidence':conf,'positive_box_fraction':ratio,'pseudo_pixels':int(fg.sum())}
def get_predictions(items,boxes,states):
    out={k:[] for k in ['single42','full512','multiscale','cropblend']}
    # Sequential GPU loading, no concurrent teachers. Accumulate in CPU half precision.
    tmp=[]
    for sd,state in states.items():
        seed(sd);net=Net().cuda();net.load_state_dict(state);net.eval()
        data=[{k:v.astype(np.float16) for k,v in views(net,x,b).items()} for x,b in zip(items,boxes)]
        if sd==42:out['single42']=[r['full512'].astype(np.float32) for r in data]
        tmp.append(data)
        del net;gc.collect();torch.cuda.empty_cache()
        print('Predictions completed seed',sd,'images',len(items),flush=True)
    for k in ['full512','multiscale','cropblend']:
        out[k]=[(a[k].astype(np.float32)+b[k].astype(np.float32))*.5 for a,b in zip(*tmp)]
    return out
def assess(items,ids,states):
    boxes=[rect(x[1]) for x in items];pred=get_predictions(items,boxes,states);results={}
    for k,vals in pred.items():
        rows=[]
        for name,item,box,probs in zip(ids,items,boxes,vals):
            ps,q=quality(item,box,probs);q.update(id=name,dice=dice_np(ps[1],item[1]),box_dice=dice_np(box,item[1]));rows.append(q)
        selected=[r for r in rows if r['accepted']]
        d=float(np.mean([r['dice'] for r in selected])) if selected else None
        bd=float(np.mean([r['box_dice'] for r in selected])) if selected else None
        passed=bool(selected and len(selected)>=math.ceil(len(rows)/3) and d>=.65 and d-bd>=.03)
        results[k]={'selected':len(selected),'total':len(rows),'coverage':len(selected)/len(rows),'dice':d,'box_dice':bd,'gain_over_box':None if d is None else d-bd,'passed':passed,'rows':rows}
        print('CALIBRATION',k,{a:b for a,b in results[k].items() if a!='rows'},flush=True)
    return results
try:
    scaling=json.loads((ROOT/'equal_epoch_metrics.json').read_text())
    general=json.loads((ROOT/'generalization_metrics.json').read_text())
    ids=scaling['split']['train_nested']['256'];dev_ids=general['split']['selection_dev'];reserve=general['split']['reserved_dev']
    assert len(ids)==256 and len(dev_ids)==len(reserve)==24 and not set(ids)&(set(dev_ids)|set(reserve))
    folder=PROJECT/'fracatlas_audit/seg_cohort'
    by={r['source_image']:r for r in [json.loads(x) for x in (folder/'manifest.jsonl').read_text().splitlines()] if r['split']=='train'}
    seen=[dh(by[n]) for n in ids+dev_ids+reserve];fresh=[]
    for n in sorted(set(by)-set(ids)-set(dev_ids)-set(reserve),key=lambda n:hashlib.sha256(('teacher-ensemble-confirm-v1:'+n).encode()).hexdigest()):
        h=dh(by[n])
        if any((h^j).bit_count()<=2 for j in seen):continue
        fresh.append(n);seen.append(h)
        if len(fresh)==24:break
    report['split']={'train':ids,'selection_dev':dev_ids,'fresh_internal_confirmation':fresh,'reserved_excluded':reserve}
    report['fresh_confirmation_minimum']=16;save()
    clean=stage(ids);dv=stage(dev_ids);dev=[unpack(x) for x in dv]
    states={}
    for sd in [42,73]:
        seed(sd);net=Net().cuda()
        hist=train(net,'teacher',sd,clean,dev,2560)
        states[sd]=state_cpu(net)
        report['teacher']['seed_'+str(sd)]=report['teacher'].pop('teacher');save()
        del net;gc.collect();torch.cuda.empty_cache()
    report['selection']=assess(dv,dev_ids,states);save()
    eligible=[k for k in ['full512','multiscale','cropblend'] if report['selection'][k]['passed']]
    winner=max(eligible,key=lambda k:(report['selection'][k]['coverage'],report['selection'][k]['dice'])) if eligible else None
    report['selected_recipe']=winner;save()
    if winner and len(fresh)>=16:
        # Recipe frozen before opening fresh labels; only evaluate the chosen recipe for the confirmation decision.
        f=stage(fresh)
        report['confirmation']=assess(f,fresh,states)[winner];save()
        if report['confirmation']['passed']:
            rows=[json.loads(x) for x in (D/'weak_train_candidates.jsonl').read_text().splitlines() if x.strip()]
            rows=[r for r in rows if r['region'] in ('elbow','forearm')];assert len(rows)==87
            items=[]
            for r in rows:
                with zipfile.ZipFile(D/r['source']) as z:im=Image.open(io.BytesIO(z.read(r['member']))).convert('L')
                w,h=im.size;mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
                for q in r['polygons']:
                    xs=q[::2];ys=q[1::2];draw.rectangle((min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h),fill=255)
                items.append(pack(im,mask))
            preds=get_predictions(items,[x[1] for x in items],states)[winner]
            accepted=[];qr=[]
            for r,x,pr in zip(rows,items,preds):
                ps,q=quality(x,x[1],pr);q.update(member=r['member'],region=r['region']);qr.append(q)
                if q['accepted']:accepted.append(ps)
            report['external']={'total':len(rows),'accepted':len(accepted),'rows':qr,'unverified_pseudo_labels':True};save()
            if len(accepted)>=24:
                def student_compare(sd):
                    for name,steps,ps in [('clean384',384,0),('clean512',512,0),('pseudo128_clean384',384,128)]:
                        seed(sd);net=Net().cuda();net.load_state_dict(states[sd])
                        train(net,name+'_'+str(sd),sd,clean,dev,steps,accepted if ps else None,ps)
                        del net;gc.collect();torch.cuda.empty_cache()
                    vals={name:report['student'][name+'_'+str(sd)]['history'][-1]['dice'] for name in ['clean384','clean512','pseudo128_clean384']}
                    vals['gain']=vals['pseudo128_clean384']-max(vals['clean384'],vals['clean512']);vals['passed']=vals['gain']>=.05
                    return vals
                report['student_comparison']=student_compare(42);save()
                if report['student_comparison']['passed']:report['student_repeat']=student_compare(73);save()
    report['status']='completed'
    report['decision']='candidate requires untouched reserve and source provenance verification before Kaggle' if report.get('student_repeat',{}).get('passed') else 'no qualified student candidate; no Kaggle submission'
    save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
