import pathlib,zipfile,hashlib,json,collections,io,math,re
import numpy as np
from PIL import Image,ImageDraw,ImageOps
D=pathlib.Path(__file__).parent; P=D.parent
out={'sources':{},'scope':'research only; polygon shape is not clinical verification; patient identifiers not available'}
def hashes(im):
    z=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    h=lambda a:sum(int(v)<<i for i,v in enumerate((a[:,1:]>a[:,:-1]).ravel()))
    return h(z),h(z[:,::-1]),hashlib.sha256(np.asarray(im.convert('L').resize((128,128))).tobytes()).hexdigest()
def polygon_stats(points):
    p=np.array(points).reshape(-1,2)
    if len(p)<3 or not np.isfinite(p).all() or p.min()<0 or p.max()>1:return None
    area=abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))/2
    box=np.prod(p.max(0)-p.min(0))
    return area,area/max(box,1e-12),len(p)
# Exclude existing FracAtlas/OrthoFrac images via hash-only cross-source comparison, no evaluation.
protected=[]
for ap in [P/'fracatlas_audit/FracAtlas.zip',P/'regional_data_audit/OrthoFrac-XR.zip',P/'regional_data_audit/MFXR.zip']:
    if not ap.exists():continue
    count=0
    with zipfile.ZipFile(ap) as z:
        for n in z.namelist():
            if not n.lower().endswith(('.jpg','.jpeg','.png')):continue
            if ap.name=='FracAtlas.zip' and '/images/' not in n.lower():continue
            try:
                with Image.open(io.BytesIO(z.read(n))) as im: h,hf,s=hashes(im)
                protected.extend([h,hf]);count+=1
            except Exception:continue
    print('Protected source',ap.name,count,flush=True)
out['protected_hashes']=len(protected)
# 4 partitions of 16 bits guarantee candidate retrieval for distance <=3.
index=collections.defaultdict(set)
def add(h):
    for k in range(4):index[k,(h>>(16*k))&65535].add(h)
def near(h):
    return any((h^v).bit_count()<=3 for k in range(4) for v in index.get((k,(h>>(16*k))&65535),()))
for h in protected:add(h)
records=[]
all_eval_stems=set()
def audit(ap,prefix,classes):
    counts=collections.Counter();stats=collections.defaultdict(list);r=[]
    with zipfile.ZipFile(ap) as z:
        names=set(z.namelist())
        for n in sorted(names):
            if not n.startswith(prefix) or not n.lower().endswith(('.jpg','.jpeg','.png')):continue
            rel=n[len(prefix):]
            parts=rel.split('/')
            if len(parts)!=3:continue
            if parts[0]=='images':
                split=parts[1];label=prefix+'labels/'+split+'/'+parts[2].rsplit('.',1)[0]+'.txt'
            elif parts[1]=='images':
                split=parts[0];label=prefix+split+'/labels/'+parts[2].rsplit('.',1)[0]+'.txt'
            else:continue
            counts['images']+=1;counts['split_'+split]+=1
            if split!='train':
                all_eval_stems.add(parts[-1].split('.rf.')[0].lower())
                try:
                    with Image.open(io.BytesIO(z.read(n))) as im: eh,ef,_=hashes(im)
                    add(eh);add(ef)
                except Exception:counts['eval_decode_failure']+=1
            if label not in names:counts['missing_label']+=1;continue
            lines=[x for x in z.read(label).decode('utf-8-sig').splitlines() if x.strip()]
            if not lines:counts['empty_label']+=1;continue
            regs=set();polys=[];bad=False
            for l in lines:
                try:
                    fields=l.split();c=classes[int(fields[0])];ps=list(map(float,fields[1:]));st=polygon_stats(ps)
                    if st is None:raise ValueError()
                    stats[c].append(st);regs.add(c);polys.append(ps)
                except Exception:bad=True;break
            if bad:counts['bad_label']+=1;continue
            if len(regs)!=1 or next(iter(regs)) not in {'wrist','elbow','forearm'}:counts['excluded_anatomy']+=1;continue
            reg=next(iter(regs));counts['target_'+reg]+=1
            try:
                raw=z.read(n)
                with Image.open(io.BytesIO(raw)) as im: h,hf,s=hashes(im);w,ht=im.size
            except Exception:counts['decode_failure']+=1;continue
            # Base Roboflow filename groups together re-encodes and augmentation variants.
            stem=n.rsplit('/',1)[-1].split('.rf.')[0].lower()
            r.append({'source':ap.name,'member':n,'split':split,'region':reg,'stem':stem,'dhash':h,'flip_hash':hf,'normalized_sha256':s,'width':w,'height':ht,'polygons':polys})
    out['sources'][ap.name]={'counts':dict(counts),'polygon_stats':{c:{'n':len(v),'median_area_fraction':float(np.median([x[0] for x in v])),'median_bbox_fill':float(np.median([x[1] for x in v])),'bbox_fill_ge_0_9':int(sum(x[1]>=.9 for x in v)),'median_vertices':float(np.median([x[2] for x in v]))} for c,v in stats.items()}}
    records.extend(r);print(ap.name,out['sources'][ap.name],flush=True)
ap=D/'bone-fracture-detection-computer-vision-project.zip'
audit(ap,'BoneFractureYolo8/',{0:'elbow',1:'fingers',2:'forearm',3:'humerus fracture',4:'humerus',5:'shoulder',6:'wrist'})
ap=D/'zenodo_verified.zip' if (D/'zenodo_verified.zip').exists() else D/'xray_frac_dateset.zip'
if ap.exists() and ap.stat().st_size==141923826:
    expected='6822bd2a729bf72b962d95c67457c9b1'
    assert hashlib.md5(ap.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(ap) as z:
        import yaml
        ys=[n for n in z.namelist() if n.endswith('data.yaml')]
        print('Zenodo yaml',ys,flush=True)
        if len(ys)==1:
            y=ys[0]; names=yaml.safe_load(z.read(y))['names']; names=dict(enumerate(names)) if isinstance(names,list) else names
            mapping={int(k):next((r for r in ['elbow','wrist','forearm'] if r in str(v).lower()),str(v).lower()) for k,v in names.items()}
            audit(ap,y[:-len('data.yaml')],mapping)
            assert out['sources'][ap.name]['counts'].get('images')==3715, 'unexpected Zenodo image count'
else:out['zenodo_status']='archive incomplete or unavailable; not included'
# Preserve all original validation/test members as exclusions, not training inputs.
for r in records:
    if r['split']!='train':add(r['dhash']);add(r['flip_hash'])
protected_stems=all_eval_stems|{r['stem'] for r in records if r['split']!='train'}
seen=set();kept=[];excluded=collections.Counter()
# Prefer original dataset over unverified derivative. Exact/near duplicate exclusion
# against all existing sources and both new source evaluation subsets.
for r in records:
    if r['split']!='train':continue
    if r['stem'] in protected_stems:excluded['source_filename_eval_overlap']+=1;continue
    if r['stem'] in seen or near(r['dhash']) or near(r['flip_hash']):excluded['duplicate_or_protected_hash']+=1;continue
    add(r['dhash']);add(r['flip_hash']);seen.add(r['stem'])
    r['supervision']='weak_polygon_unverified';kept.append(r)
out['candidate_train_counts']=dict(collections.Counter((r['region']) for r in kept))
out['exclusion_counts']=dict(excluded)
out['candidate_total']=len(kept)
out['limitations']=['cross-source wrist GRAZPEDWRI images not locally available for hash comparison; do not train a replacement wrist model or evaluate frozen wrist holdout using these data until screened','near-duplicate hash cannot establish patient independence','unverified polygons are weak labels, not expert ground truth','source test and validation are exclusion-only; no outcome evaluation']
(D/'weak_train_candidates.jsonl').write_text('\n'.join(json.dumps(r) for r in kept))
(D/'audit_report.tmp').write_text(json.dumps(out,indent=2));(D/'audit_report.tmp').replace(D/'audit_report.json')
print('AUDIT_COMPLETE',json.dumps(out),flush=True)
