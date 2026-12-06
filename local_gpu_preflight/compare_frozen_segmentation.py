"""One-time paired comparison: exact V4 inference and retained 256-image model. No tuning on test."""
from pathlib import Path
import ast,csv,io,json,hashlib,math,zipfile,random,gc,sys
from collections import defaultdict,Counter
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
P=Path(__file__).resolve().parent.parent
R=P/'regional_results';O=R/'segmentation_reduced_mit_b0';O.mkdir(exist_ok=True)
receipt=O/'paired_final_comparison.json'
if receipt.exists():raise RuntimeError('Comparison receipt already exists; inspect, do not re-open test automatically')
report={'status':'preflight','clinical_release':False,'publisher_test_evaluated':False,'test_policy':'publisher test 63, same metadata/polygon rules as V4; exclude exact duplicates and dHash <=2 versus any eligible V4 development image and earlier eligible test case, label-independent identity check; no threshold adjustment; shared V4 768 reference grid; paired case bootstrap is descriptive because patient IDs absent'}
def save():
    q=receipt.with_suffix('.tmp');q.write_text(json.dumps(report,indent=2));q.replace(receipt)
def sha(b):return hashlib.sha256(b).hexdigest()
def checkpoint(ref):
    with zipfile.ZipFile(P/ref['archive']) as z:b=z.read(ref['member'])
    assert sha(b)==ref['sha256']
    ck=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True);assert ck['epoch']==ref['epoch_zero_based']
    return ck
def read_source(z,n):
    im=Image.open(io.BytesIO(z.read('FracAtlas/images/Fractured/'+n))).convert('L')
    return im
def hashes(im):
    t=np.asarray(im.resize((9,8),Image.Resampling.BILINEAR));h=sum(int(v)<<i for i,v in enumerate((t[:,1:]>t[:,:-1]).ravel()))
    return sha(str(im.size).encode()+im.tobytes()),h
def metric(q,y,v):
    a=(q>=.5)&v.bool();b=y.bool()&v.bool();tp=int((a&b).sum());n=int(b.sum());m=int(a.sum())
    return {'dice':2*tp/max(1,n+m),'recall':tp/max(1,n),'precision':tp/max(1,m),'zero_dice':tp==0}
def summary(rows,key):
    return {k:float(np.mean([r[key][k] for r in rows])) for k in ['dice','recall','precision','zero_dice']}
def main():
    repeat=json.loads((P/'local_gpu_preflight/retained_repeat.json').read_text())
    assert repeat['status']=='completed'
    c=json.loads((O/'comparison_contract.json').read_text())
    f=json.loads((R/'segmentation_roi_v4/fallback_selection.json').read_text())
    assert sha((R/'segmentation_roi_v4/fallback_selection.json').read_bytes())==c['v4_receipt_sha256']
    assert f['status']=='frozen_primary_candidate'
    selected=repeat['frozen_selection'];assert selected==json.loads((O/'frozen_selection.json').read_text())
    raw=(P/selected['checkpoint']).read_bytes();assert sha(raw)==selected['sha256']
    report.update(frozen_v4=f['checkpoint_members'],frozen_reduced=selected,reproduction=repeat['reproduction'],decision_rule=c['policy']['publisher_test_selection']);save()
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    nbpath=P/f['inference']['notebook'];assert sha(nbpath.read_bytes())==f['inference']['notebook_sha256']
    nb=json.loads(nbpath.read_text(encoding='utf-8'));bundle=ast.literal_eval(ast.parse(''.join(nb['cells'][2]['source'])).body[0].value)
    ns={};exec(compile(bundle['fractureiq/model.py'],'v4_original_model','exec'),ns)
    sys.path.insert(0,str(R/'segmentation_roi_v4/FractureIQ_seg_roi_v4'))
    from fractureiq.data import transform
    # Isolate V4 helpers from reduced architecture names.
    v4={'torch':torch,'nn':nn,'F':F,'np':np,'Image':Image,'SIZE':1536,'EVAL':768,'CROP':512}
    for i,names in [(4,{'norm','overlap','proposals'}),(5,{'region','Block','up','RoiMask','segforward'})]:
        for node in ast.parse(''.join(nb['cells'][i]['source'])).body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),'v4_helpers','exec'),v4)
    # Same proposal policy; original proposals() calls full(r,512) on a native canvas.
    v4['full']=lambda r,sz:v4['norm'](r['native'],sz)
    refs=f['checkpoint_members']
    v4models={}
    for k in ['proposal_detector','global','tile']:
        ck=checkpoint(refs[k]);m=ns['FractureModel'](pretrained=False,variant='legacy');m.load_state_dict(ck['model']);v4models[k]=m.cuda().eval()
    ck=checkpoint(refs['roi']);roi=v4['RoiMask'](ns['FractureModel'](pretrained=False,variant='legacy').encoder);roi.load_state_dict(ck['model']);roi.cuda().eval()
    v4['det']=v4models['proposal_detector']
    # Reduced model class and source weights from exact local pilot source.
    wrist_nb=json.loads((P/'kaggle_wrist/FractureIQ_GPU_Readiness.ipynb').read_text(encoding='utf-8'))
    wb=ast.literal_eval(ast.parse(''.join(wrist_nb['cells'][2]['source'])).body[0].value)
    wn={};exec(compile(wb['fractureiq/model.py'],'wrist_model','exec'),wn)
    with zipfile.ZipFile(P/'results_v2/FractureIQ/fractureiq-checkpoints.zip') as z:wraw=z.read('joint/last.pt')
    assert sha(wraw)=='2b7ec8ca130eb6b9e582bafd1619a3076936f6717cdfac8c6d6298b134450274'
    rn={'torch':torch,'nn':nn,'F':F,'np':np,'Image':Image,'FractureModel':wn['FractureModel'],'wrist':torch.load(io.BytesIO(wraw),map_location='cpu',weights_only=True),'SIZE':512}
    for node in ast.parse((R/'segmentation_final_v6_local/code/v6_helpers.py').read_text()).body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in ['up','Block','Legacy','New','Net','letterbox']:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'reduced_helpers','exec'),rn)
    m=rn['Net']();ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);m.load_state_dict(ck['model'],strict=True);m.cuda().eval();assert ck['seed']==selected['seed'] and ck['step']==selected['step']
    archive=P/'fracatlas_audit/FracAtlas.zip'
    assert hashlib.file_digest(archive.open('rb'),'md5').hexdigest()=='fe9da2c7c285915ebee69dfdab8fd396'
    rows=[json.loads(x) for x in (P/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines()]
    assert Counter(r['split'] for r in rows)=={'train':348,'val':37}
    allnames={r['source_image'] for r in rows};assert set(c['training_ids'])<=allnames and set(c['selection_ids'])<=allnames
    pos=[(a,b) for a in range(0,385,192) for b in range(0,385,192)]
    w=torch.hann_window(384,periodic=False).clamp_min(.1);weight=w[:,None]*w[None,:]
    @torch.no_grad()
    def predict_v4(im,x):
        w,h=im.size;scale=min(1536/w,1536/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(1536-nw)//2,(1536-nh)//2
        native=Image.new('L',(1536,1536));native.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
        prop=v4['proposals']({'native':native});rects=[v4['region'](p[0]) for p in prop]
        small=F.interpolate(x[None],size=(512,512),mode='bilinear',align_corners=False)
        gp=F.interpolate(v4['segforward'](v4models['global'],small.cuda()).sigmoid()[:,None],size=(768,768),mode='bilinear',align_corners=False)[0,0].cpu()
        tiles=torch.stack([x[:,a:a+384,b:b+384] for a,b in pos]);pp=torch.cat([v4['segforward'](v4models['tile'],t.cuda()).sigmoid().cpu() for t in tiles.split(4)])
        total=torch.zeros(768,768);denom=torch.zeros_like(total)
        for (a,b),q in zip(pos,pp):total[a:a+384,b:b+384]+=q*weight;denom[a:a+384,b:b+384]+=weight
        z=(gp+total/denom.clamp_min(1e-6))*.5
        local=torch.zeros_like(z);seen=torch.zeros_like(z,dtype=torch.bool)
        if rects:
            xs=torch.stack([v4['norm'](native.crop(rect),512) for rect in rects]);pp=torch.cat([roi(t.cuda()).sigmoid().cpu() for t in xs.split(4)])
            for (a,b,c,d),p in zip(rects,pp):
                a,b,c,d=a//2,b//2,(c+1)//2,(d+1)//2
                q=F.interpolate(p[None,None],size=(d-b,c-a),mode='bilinear',align_corners=False)[0,0]
                local[b:d,a:c]=torch.maximum(local[b:d,a:c],q);seen[b:d,a:c]=True
        return torch.where(seen,.65*local+.35*z,z),z
    @torch.no_grad()
    def predict_reduced(im,mask,vref=None):
        if vref is None:x,y,v=rn['letterbox'](im,mask)
        else:
            # Test inference geometry uses image dimensions only, including subpixel fractures.
            w,h=im.size;scale=min(512/w,512/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(512-nw)//2,(512-nh)//2
            xx=Image.new('L',(512,512));xx.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
            x=torch.from_numpy(np.array(xx,dtype=np.float32)/255).repeat(3,1,1)
            x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            v=torch.zeros(512,512);v[b:b+nh,a:a+nw]=1
        with torch.autocast('cuda',dtype=torch.float16):p,_=m(x[None].cuda())
        q=p[0].float().sigmoid().cpu()
        if vref is None:return q,y,v
        ys,xs=torch.where(v.bool());yt,xt=torch.where(vref.bool())
        q=q[ys.min():ys.max()+1,xs.min():xs.max()+1]
        canvas=torch.zeros_like(vref);canvas[yt.min():yt.max()+1,xt.min():xt.max()+1]=F.interpolate(q[None,None],size=(int(yt.max()-yt.min()+1),int(xt.max()-xt.min()+1)),mode='bilinear',align_corners=False)[0,0]
        return canvas
    with zipfile.ZipFile(archive) as z:
        coco=json.loads(z.read('FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'));pics={i['file_name']:i for i in coco['images']};anns=defaultdict(list)
        for a in coco['annotations']:anns[a['image_id']].append(a)
        meta={r['image_id']:r for r in csv.DictReader(z.read('FracAtlas/dataset.csv').decode('utf-8-sig').splitlines())}
        def native_mask(im,name):
            pic=pics[name];assert im.size==(pic['width'],pic['height']);mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
            for a in anns[pic['id']]:
                for poly in a['segmentation']:draw.polygon(list(zip(poly[::2],poly[1::2])),fill=255)
            return mask
        def reference(im,staged_mask):
            x,(a,b,w,h,_,_)=transform(im,768);canvas=Image.new('L',(768,768));canvas.paste(staged_mask.resize((w,h),Image.Resampling.NEAREST),(a,b))
            y=torch.from_numpy((np.array(canvas)>0).astype(np.float32));v=torch.zeros_like(y);v[b:b+h,a:a+w]=1
            return x,y,v
        # Preflight exact V4 on all original publisher development cases using original staged masks.
        folder=P/'fracatlas_audit/seg_cohort';devscores=[]
        for row in [r for r in rows if r['split']=='val']:
            im=read_source(z,row['source_image'])
            with Image.open(folder/row['image']) as sim,Image.open(folder/row['mask']) as sm:x,y,v=reference(sim,sm)
            q,v3=predict_v4(im,x);devscores.append((metric(q,y,v)['dice'],metric(v3,y,v)['dice']))
        got=float(np.mean([a for a,b in devscores]));g3=float(np.mean([b for a,b in devscores]))
        ref=f['development_metrics'];report['v4_development_parity']={'observed':got,'expected':ref['v4_fused_dice'],'v3_observed':g3,'v3_expected':ref['v3_matched_dice'],'passed':abs(got-ref['v4_fused_dice'])<=.015 and abs(g3-ref['v3_matched_dice'])<=.015};save()
        print('V4 PARITY',report['v4_development_parity'],flush=True)
        assert report['v4_development_parity']['passed'],'V4 parity failure, test not opened'
        devscore=[]
        for name in c['selection_ids']:
            im=read_source(z,name);q,y,v=predict_reduced(im,native_mask(im,name));devscore.append(metric(q,y,v)['dice'])
        avg=float(np.mean(devscore));report['reduced_development_parity']={'observed':avg,'expected':selected['development_dice'],'passed':abs(avg-selected['development_dice'])<=.005};save()
        print('REDUCED PARITY',report['reduced_development_parity'],flush=True)
        assert report['reduced_development_parity']['passed'],'reduced parity failure, test not opened'
        # No test predictions until parity is confirmed and all checkpoint hashes verified.
        devhash=[hashes(read_source(z,n)) for n in sorted(allnames)];exact={a for a,b in devhash};ph=[b for a,b in devhash]
        test=[r['image_id'] for r in csv.DictReader(z.read('FracAtlas/Utilities/Fracture Split/test.csv').decode('utf-8-sig').splitlines())];assert len(test)==63 and not set(test)&allnames
        eligible=[];excluded={}
        for name in test:
            r=meta.get(name);pic=pics.get(name)
            if not r or not pic or r['fractured']!='1' or any(r[k]=='1' for k in ['hardware','mixed','multiscan']):excluded[name]='metadata_or_confounded';continue
            im=read_source(z,name);w,h=im.size
            if (w,h)!=(pic['width'],pic['height']):excluded[name]='shape_mismatch';continue
            aa=anns[pic['id']]
            if not aa or len(aa)!=int(r['fracture_count']):excluded[name]='count_mismatch';continue
            dg,dh=hashes(im)
            if dg in exact or any((dh^v).bit_count()<=2 for v in ph):excluded[name]='duplicate';continue
            sim=im.copy();sim.thumbnail((768,768),Image.Resampling.LANCZOS);nw,nh=sim.size
            sm=Image.new('L',sim.size);draw=ImageDraw.Draw(sm);ok=True
            for a in aa:
                if a['category_id']!=1 or a.get('iscrowd',0) or not isinstance(a['segmentation'],list):ok=False;break
                for poly in a['segmentation']:
                    if len(poly)<6 or len(poly)%2 or any(not math.isfinite(v) for v in poly) or any(not(0<=x<=w and 0<=y<=h) for x,y in zip(poly[::2],poly[1::2])):ok=False;break
                    draw.polygon([(x*nw/w,y*nh/h) for x,y in zip(poly[::2],poly[1::2])],fill=255)
            if not ok or not sm.getbbox():excluded[name]='invalid_mask';continue
            exact.add(dg);ph.append(dh);eligible.append(name)
        report['test_audit']={'publisher_test_count':63,'eligible_ids':eligible,'excluded':excluded,'eligible_count':len(eligible),'patient_independence_unverified':True};save()
        assert len(eligible)>=15,'too few eligible test records; retain V4 without claiming comparative result'
        report.update(status='evaluating',publisher_test_evaluated=True);save()
        results=[]
        for name in eligible:
            im=read_source(z,name);w,h=im.size;sim=im.copy();sim.thumbnail((768,768),Image.Resampling.LANCZOS);nw,nh=sim.size
            sm=Image.new('L',sim.size);draw=ImageDraw.Draw(sm)
            for a in anns[pics[name]['id']]:
                for poly in a['segmentation']:draw.polygon([(x*nw/w,y*nh/h) for x,y in zip(poly[::2],poly[1::2])],fill=255)
            x,y,v=reference(sim,sm);q,_=predict_v4(im,x);p=predict_reduced(im,None,v)
            results.append({'source_image':name,'hand_flag':meta[name]['hand']=='1','v4':metric(q,y,v),'reduced':metric(p,y,v)})
            report['cases']=results;save()
            print('PAIRED TEST',len(results),'/',len(eligible),flush=True)
        v4sum=summary(results,'v4');redsum=summary(results,'reduced');delta=np.asarray([r['reduced']['dice']-r['v4']['dice'] for r in results]);rng=np.random.default_rng(42073)
        boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1);ci=[float(v) for v in np.percentile(boot,[2.5,97.5])]
        gain=float(delta.mean());rec=redsum['recall']-v4sum['recall']
        qualified=bool(gain>=.05 and ci[0]>0 and rec>=-.02 and all(r['within_tolerance'] for r in repeat['reproduction'].values()))
        winner='Reduced MiT-B0' if qualified else 'V4'
        report.update(status='completed',metrics={'v4':v4sum,'reduced':redsum,'dice_delta':gain,'paired_case_bootstrap_ci95':ci,'recall_delta':rec},selected=winner,decision='final comparative academic selection; test consumed for selection, no further tuning, independent confirmation still needed',qualified_reduced=qualified);save()
        final={'status':'final_academic_selection','candidate':winner,'comparison_receipt':str(receipt.relative_to(P)),'comparison_sha256':sha(receipt.read_bytes()),'selected_checkpoint':selected if qualified else f['checkpoint_members'],'clinical_release':False,'publisher_test_used_for_comparative_selection':True,'no_more_segmentation_architecture_trials':True}
        (R/'segmentation_final_selection.json').write_text(json.dumps(final,indent=2));print('FINAL SELECTION',winner,report['metrics'],flush=True)
save()
try:main()
except Exception as e:report.update(status='failed',error=repr(e));save();raise
finally:gc.collect();torch.cuda.empty_cache()
