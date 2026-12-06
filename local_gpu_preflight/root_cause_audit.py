import json,hashlib,zipfile,io,csv
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
root=Path(__file__).resolve().parent; project=root.parent
old=json.loads((root/'metrics.json').read_text())
folder=project/'fracatlas_audit/seg_cohort'
rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()]
sel=set(old['segmentation_split']['train']+old['segmentation_split']['inner_dev'])
rows=[r for r in rows if r['source_image'] in sel and r['split']=='train']
assert len(rows)==88
stats={}
for sz in [256,384,512,768]:
    fractions=[]; vanished=0; bbox=[]; small=[]
    for r in rows:
        with Image.open(folder/r['mask']) as m:
            m=m.convert('L'); w,h=m.size; scale=min(sz/w,sz/h)
            nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
            a=np.array(m.resize((nw,nh),Image.Resampling.NEAREST))>0
            n=int(a.sum());fractions.append(n/(nw*nh));vanished+=n==0
            if n:
                y,x=np.where(a);bbox.append(min(int(x.max()-x.min()+1),int(y.max()-y.min()+1)))
                small.append(n<64)
    stats[str(sz)]={'median_mask_fraction':float(np.median(fractions)),'p10_mask_fraction':float(np.percentile(fractions,10)),'vanished_masks':vanished,'mask_under_64_pixels':int(sum(small)),'median_short_bbox_side':float(np.median(bbox))}
with zipfile.ZipFile(project/'regional_data_audit/OrthoFrac-XR.zip') as z:
    meta={r['id']:r for r in csv.DictReader(z.read('OrthoFrac-XR/Bone_metadata.csv').decode('utf-8-sig').splitlines())}
    elbow=[json.loads(s) for s in (project/'regional_data_audit/ortho_cohort/manifest.jsonl').read_text().splitlines()]
    by={r['source_id']:r for r in elbow if r['group']=='elbow'}
    counts={}
    for k,ids in old['elbow_split'].items():
        c=Counter()
        for i in ids:
            r=by[i]; a=float(meta[i]['age']);c[f"{r['label']}/{ 'pediatric' if a<18 else 'adult'}"]+=1
        counts[k]=dict(c)
report={'segmentation':stats,'elbow_age_label_counts':counts,'scope':'local training-derived subsets only; no publisher test opened'}
(root/'root_cause_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
