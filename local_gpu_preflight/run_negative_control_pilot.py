"""Audited FracAtlas negative-control pilot: same positive exposures, extra verified negative supervision."""
from pathlib import Path
import ast,csv,collections,copy,gc,hashlib,io,json,random,sys,time,zipfile
from collections import defaultdict
from PIL import Image,ImageDraw
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
project=Path(__file__).resolve().parent.parent
D=project/'segmentation_data_expansion'
report={'status':'running','scope':'dataset-label verified negatives, not clinician independently verified; local selection only; positive test image identity hashes only, no test mask or inference; no patient IDs','trials':{}}
def save():
    p=D/'negative_control_pilot.tmp';p.write_text(json.dumps(report,indent=2));p.replace(D/'negative_control_pilot.json')
save()
try:
    archive=project/'fracatlas_audit/FracAtlas.zip'
    assert hashlib.file_digest(archive.open('rb'),'md5').hexdigest()=='fe9da2c7c285915ebee69dfdab8fd396'
    local=project/'local_gpu_preflight'
    eq=json.loads((local/'equal_epoch_metrics.json').read_text());ens=json.loads((D/'teacher_ensemble.json').read_text())
    ids=eq['split']['train_nested']['128'];dev=eq['split']['selection_dev'];protected=set(eq['split']['reserved_dev'])|set(ens['split']['fresh_internal_confirmation'])
    assert len(ids)==128 and len(dev)==24 and not set(ids)&(set(dev)|protected)
    def hashes(im):
        x=np.asarray(im.resize((9,8),Image.Resampling.BILINEAR));h=sum(int(v)<<i for i,v in enumerate((x[:,1:]>x[:,:-1]).ravel()))
        x=x[:,::-1];hf=sum(int(v)<<i for i,v in enumerate((x[:,1:]>x[:,:-1]).ravel()))
        return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest(),h,hf
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(z.read('FracAtlas/dataset.csv').decode('utf-8-sig').splitlines()))
        counts=collections.Counter(r['image_id'] for r in rows)
        coco=json.loads(z.read('FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'))
        annotated={r['file_name'] for r in coco['images']}
        positives=[n for n in z.namelist() if n.startswith('FracAtlas/images/Fractured/') and n.lower().endswith(('.jpg','.jpeg','.png'))]
        negative_names={Path(n).name:n for n in z.namelist() if n.startswith('FracAtlas/images/Non_fractured/') and n.lower().endswith(('.jpg','.jpeg','.png'))}
        exact=set();ph=set();positive_names={Path(n).name for n in positives}
        for n in positives:
            with Image.open(io.BytesIO(z.read(n))) as raw:dg,h,hf=hashes(raw.convert('L'))
            exact.add(dg);ph.update([h,hf])
        # Metadata filtering: single-view hand/upper extremity flag, no cast/hardware, no fractures.
        reject=collections.Counter();eligible=[]
        for r in sorted(rows,key=lambda r:hashlib.sha256(('negative-control-v1:'+r['image_id']).encode()).hexdigest()):
            n=r['image_id']
            if r['fractured']!='0':continue
            if counts[n]!=1 or r['fracture_count']!='0' or n in annotated or n in positive_names or n not in negative_names:reject['label_or_identity_conflict']+=1;continue
            if r['hardware']!='0' or r['mixed']!='0' or r['multiscan']!='0':reject['confounded']+=1;continue
            if r['hand']!='1' or any(r[k]!='0' for k in ['leg','hip','shoulder']):reject['not_hand_flag_only']+=1;continue
            try:
                with Image.open(io.BytesIO(z.read(negative_names[n]))) as raw:im=raw.convert('L')
                if min(im.size)<32:reject['small']+=1;continue
                dg,h,hf=hashes(im)
                if dg in exact or any((h^v).bit_count()<=3 for v in ph):reject['duplicate_or_near_duplicate']+=1;continue
                exact.add(dg);ph.update([h,hf]);eligible.append(n)
            except Exception:reject['decode_error']+=1
        report['audit']={'metadata_rows':len(rows),'metadata_negative':sum(r['fractured']=='0' for r in rows),'negative_files':len(negative_names),'positive_identity_screen':len(positives),'eligible_hand_flag_negatives':len(eligible),'excluded':dict(reject),'dhash_max_distance':3,'screened_against_all_positive_identities_and_each_other':True};save()
        print('NEGATIVE AUDIT',report['audit'],flush=True)
        assert len(eligible)>=96,'too few eligible negatives'
        # Freeze train, development and untouched internal negative confirmation.
        nval=min(48,len(eligible)//5);nreserve=nval;ntrain=min(128,len(eligible)-nval-nreserve)
        neg_train=eligible[:ntrain];neg_dev=eligible[ntrain:ntrain+nval];neg_reserve=eligible[ntrain+nval:ntrain+nval+nreserve]
        report['split']={'positive_train':ids,'positive_dev':dev,'negative_train':neg_train,'negative_dev':neg_dev,'negative_reserve':neg_reserve,'excluded_positive_confirmation_count':len(protected)};save()
        assert not set(neg_train)&(set(neg_dev)|set(neg_reserve))
        # Same verified V6 architecture, loss and per-image flipping.
        src=project/'regional_results/segmentation_final_v6_local/code'
        sys.path.insert(0,str(src))
        from fractureiq.model import FractureModel
        with zipfile.ZipFile(project/'results_v2/FractureIQ/fractureiq-checkpoints.zip') as w:raw=w.read('joint/last.pt')
        assert hashlib.sha256(raw).hexdigest()=='2b7ec8ca130eb6b9e582bafd1619a3076936f6717cdfac8c6d6298b134450274'
        wrist=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);SIZE=512
        helpers=(src/'v6_helpers.py').read_text(encoding='utf-8')
        for node in ast.parse(helpers).body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):exec(compile(ast.Module(body=[node],type_ignores=[]),'helpers','exec'),globals())
        def prep_neg(names):
            out=[]
            for n in names:
                im=Image.open(io.BytesIO(z.read(negative_names[n]))).convert('L')
                w,h=im.size;s=min(SIZE/w,SIZE/h);nw,nh=max(1,round(w*s)),max(1,round(h*s));a,b=(SIZE-nw)//2,(SIZE-nh)//2
                x=Image.new('L',(SIZE,SIZE));x.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
                x=torch.from_numpy(np.array(x,dtype=np.float32)/255).repeat(3,1,1);x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
                y=torch.zeros(SIZE,SIZE);v=y.clone();v[b:b+nh,a:a+nw]=1
                out.append((x,y,v))
            return out
        nt=prep_neg(neg_train);nv=prep_neg(neg_dev)
    def prepare(names):
        out=[]
        for j in range(0,len(names),4):out += [letterbox(im,m) for _,im,m in native_images(names[j:j+4])]
        return out
    tr=prepare(ids);va=prepare(dev)
    report['budget']={'steps_each':768,'positive_batch':2,'extra_negative_batch_every_2_steps':2,'negative_loss_weight':.35,'seed':42,'comparison':'same positive draws and optimizer steps; extra negative compute in treatment; fixed final step','negative_metrics':'fraction any predicted positive pixel and fraction >=0.1% valid area, mean predicted foreground fraction'};save()
    @torch.no_grad()
    def neg_score(model):
        model.eval();areas=[]
        for j in range(0,len(nv),2):
            x,_,v=batch_data(nv,list(range(j,min(j+2,len(nv)))))
            with torch.autocast('cuda',dtype=torch.float16):p,_=model(x)
            a=((p.float().sigmoid()>=.5)&v.bool()).sum((1,2))/v.sum((1,2)).clamp_min(1)
            areas+=a.cpu().tolist()
        return {'any_positive_rate':float(np.mean([a>0 for a in areas])),'area_ge_0_001_rate':float(np.mean([a>=.001 for a in areas])),'mean_foreground_fraction':float(np.mean(areas))}
    def fit(name,extra,sd=42):
        seed(sd);rng=random.Random(sd);nrng=random.Random(sd+1000);model=Net().cuda()
        opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in model.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
        sc=torch.amp.GradScaler('cuda');hist=[];order=[];pos=0;skips=0
        def aug(data,idx,r):
            rows=[]
            for i in idx:
                x,y,v=data[i]
                if r.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
                rows.append((x,y,v))
            return batch_data(rows,list(range(len(rows))))
        for step in range(1,769):
            if pos>=len(order):order=list(range(len(tr)));rng.shuffle(order);pos=0
            ix=order[pos:pos+2];pos+=2;x,y,v=aug(tr,ix,rng)
            model.train();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):p,l=model(x);loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss);sc.scale(loss).backward()
            if extra and step%2==0:
                x,y,v=aug(nt,nrng.sample(range(len(nt)),2),nrng)
                with torch.autocast('cuda',dtype=torch.float16):
                    p,l=model(x);lossn=(F.softplus(p.float())*v).sum()/v.sum().clamp_min(1)+.15*F.softplus(l.float()).mean()
                assert torch.isfinite(lossn);sc.scale(.35*lossn).backward()
            scale=sc.get_scale();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5.);sc.step(opt);sc.update();skips+=int(sc.get_scale()<scale)
            if step%256==0:
                rec={'step':step,'positive':evaluate(model,va),'negative':neg_score(model),'amp_skips':skips};hist.append(rec);report['trials'][name]={'history':hist,'final':rec};save()
                print(name,step,'positive Dice',rec['positive']['dice'],'negative',rec['negative'],flush=True)
        del model,opt,sc;gc.collect();torch.cuda.empty_cache()
    fit('positive_only',False);fit('positive_plus_negative',True)
    a=report['trials']['positive_only']['final'];b=report['trials']['positive_plus_negative']['final']
    delta=b['positive']['dice']-a['positive']['dice'];reduction=a['negative']['area_ge_0_001_rate']-b['negative']['area_ge_0_001_rate']
    report['comparison']={'positive_dice_delta':delta,'negative_area_false_positive_rate_reduction':reduction,'passed':bool(delta>=-.02 and reduction>=.10),'repeat_required':True}
    report['status']='completed';save()
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
