"""Controlled weak-supervision add-on pilot, corrected audited cohort. No test/reserve or saved weights."""
from pathlib import Path
p=Path(__file__).with_name('run_root_cause_gpu.py')
s=p.read_text(encoding='utf-8')
exec(compile(s[:s.rindex('\ntry:\n    native=native_images')].replace('\nsave()\ndef seed(v):','\ndef seed(v):',1),str(p),'exec'))
D=PROJECT/'segmentation_data_expansion'
report={'status':'running','scope':'local selection only; no reserve or publisher test evaluation; weak localization only','trials':{},'gate':{'min_dice':.45,'gain_vs_both_clean_controls':.05,'repeat_required':True}}
def save():
    q=D/'matched_auxiliary.tmp';q.write_text(json.dumps(report,indent=2));q.replace(D/'matched_auxiliary.json')
save()
try:
    audit=json.loads((D/'audit_report.json').read_text())
    assert audit['sources']['zenodo_verified.zip']['counts']['images']==3715
    rows=[json.loads(x) for x in (D/'weak_train_candidates.jsonl').read_text().splitlines() if x.strip()]
    assert len(rows)==audit['candidate_total']==118
    candidates=[r for r in rows if r['region'] in ('elbow','forearm')]
    assert len(candidates)==87 and all(r['split']=='train' for r in candidates)
    weak=[]
    for r in candidates:
        with zipfile.ZipFile(D/r['source']) as z:im=Image.open(io.BytesIO(z.read(r['member']))).convert('L')
        w,h=im.size;mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
        for q in r['polygons']:
            xs=q[::2];ys=q[1::2];draw.rectangle((min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h),fill=255)
        weak.append(letterbox(im,mask))
    ids=old['segmentation_split']
    clean=[letterbox(im,m) for _,im,m in native_images(ids['train'])]
    va=[letterbox(im,m) for _,im,m in native_images(ids['inner_dev'])]
    assert len(clean)==64 and len(va)==24
    report['cohort']={'weak':len(weak),'elbow':48,'forearm':39,'clean':len(clean),'dev':len(va),'manifest_sha256':hashlib.sha256((D/'weak_train_candidates.jsonl').read_bytes()).hexdigest()}
    save()
    def run(name,sd,aux):
        seed(sd);rng_clean=random.Random(sd);rng_weak=random.Random(sd+9000)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        net=Net().cuda();sc=torch.amp.GradScaler('cuda')
        opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
        hist=[];clean_steps=0;weak_steps=0;skips=0
        for step in range(1,513):
            isweak=aux and step<=128
            ds=weak if isweak else clean;rng=rng_weak if isweak else rng_clean
            x,y,v=batch_data(ds,rng.sample(range(len(ds)),2));net.train()
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p,l=net(x)
                if isweak:
                    t=F.adaptive_max_pool2d(y[:,None],l.shape[-2:])[:,0]
                    valid=F.adaptive_avg_pool2d(v[:,None],l.shape[-2:])[:,0]>.5
                    bce=F.binary_cross_entropy_with_logits(l.float(),t,reduction='none')
                    pos=t*valid;neg=(1-t)*valid
                    loss=.5*(bce*pos).sum()/pos.sum().clamp_min(1)+.5*(bce*neg).sum()/neg.sum().clamp_min(1)
                else:loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss)
            scale=sc.get_scale();sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
            weak_steps+=int(isweak);clean_steps+=int(not isweak)
            if (not isweak and clean_steps in [128,192,256,320,384,448,512]) or (isweak and weak_steps==128):
                rec=evaluate(net,va);rec.update(step=step,clean_steps=clean_steps,weak_steps=weak_steps,amp_skips=skips,peak_mib=torch.cuda.max_memory_allocated()/2**20)
                hist.append(rec);report['trials'][name]={'seed':sd,'aux':aux,'history':hist};save()
                print(name,'total',step,'clean',clean_steps,'weak',weak_steps,'dice',rec['dice'],flush=True)
        del net,opt,sc;gc.collect();torch.cuda.empty_cache()
    def compare(sd):
        b=report['trials']['clean_'+str(sd)]['history'];c=report['trials']['aux_'+str(sd)]['history']
        b384=max(x['dice'] for x in b if 192<=x['clean_steps']<=384)
        b512=max(x['dice'] for x in b if x['clean_steps']>=192)
        a384=max(x['dice'] for x in c if 192<=x['clean_steps']<=384)
        return {'clean384':b384,'clean512':b512,'aux128_clean384':a384,'gain_vs_clean384':a384-b384,'gain_vs_clean512':a384-b512,'passed':a384>=.45 and a384-max(b384,b512)>=.05}
    run('clean_42',42,False);run('aux_42',42,True)
    report['selection']=compare(42);save()
    if report['selection']['passed']:
        run('clean_73',73,False);run('aux_73',73,True);report['repeat']=compare(73);save()
    report['status']='completed';report['decision']='reserve confirmation and complete provenance screening required' if report.get('repeat',{}).get('passed') else 'reject this auxiliary recipe; no Kaggle submission';save()
except Exception as e:report['status']='failed';report['error']=repr(e);save();raise
finally:gc.collect();torch.cuda.empty_cache()
