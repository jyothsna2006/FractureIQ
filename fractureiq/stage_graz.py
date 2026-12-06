"""Verify official GRAZ archives, stage bounded images and seal patient splits."""
import argparse,csv,hashlib,io,json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

PARTS=[f'images_part{i}.zip' for i in range(1,5)]

def verify(path, receipts):
    spec=receipts[path.name]
    with path.open('rb') as stream:
        actual=hashlib.file_digest(stream,'md5').hexdigest()
    if actual!=spec['publisher_md5'] or path.stat().st_size!=spec['publisher_bytes']:
        raise ValueError(f'Publisher integrity mismatch: {path.name}')
    return actual

def pixel_image(raw):
    h,w=raw.shape
    scale=min(1,640/max(h,w))
    raw=cv2.resize(raw,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    if raw.dtype==np.uint8:
        return Image.fromarray(raw)
    low,high=np.percentile(raw,[.5,99.5])
    return Image.fromarray(np.clip((raw-low)*255/max(high-low,1),0,255).astype(np.uint8))

def stage(path,source,out,receipts):
    digest=verify(path,receipts)
    rows,counts=[],Counter()
    with (source/'dataset.csv').open(encoding='utf-8-sig') as f:
        metadata={row['filestem']:row for row in csv.DictReader(f)}
    (out/'images').mkdir(parents=True,exist_ok=True)
    with ZipFile(path) as images, ZipFile(source/'folder_structure.zip') as annotations:
        names={Path(i).stem:i for i in annotations.namelist() if i.startswith('yolov5/') and i.endswith('.txt')}
        for member in images.namelist():
            if not member.lower().endswith('.png'):
                continue
            counts['images']+=1
            stem=Path(member).stem
            row=metadata.get(stem)
            try:
                raw=cv2.imdecode(np.frombuffer(images.read(member),dtype=np.uint8),cv2.IMREAD_UNCHANGED)
                if raw is None or raw.ndim!=2 or min(raw.shape)<32:
                    raise ValueError('Invalid radiograph')
            except Exception:
                counts['corrupt']+=1
                continue
            if not row or not row['patient_id']:
                counts['missing_metadata']+=1
                continue
            if any(row[k]=='1' for k in ('cast','metal','diagnosis_uncertain')):
                counts['confounded']+=1
                continue
            tag=row['fracture_visible']
            label=1 if tag=='1' else 0 if tag=='0' or not (tag or row['ao_classification']) else None
            if label is None:
                counts['ambiguous_label']+=1
                continue
            boxes=[]
            if stem in names:
                for line in annotations.read(names[stem]).decode().splitlines():
                    category,x,y,w,h=map(float,line.split())
                    if category==3:
                        boxes.append([max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)])
            if label==0 and boxes or any(b[0]>=b[2] or b[1]>=b[3] for b in boxes):
                counts['contradictory_or_invalid_boxes']+=1
                continue
            image=pixel_image(raw)
            small=np.asarray(image.resize((9,8),Image.Resampling.BILINEAR))
            signature=int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes())
            key=hashlib.sha256(stem.encode()).hexdigest()[:24]
            rel=f'images/{key}.png'
            image.save(out/rel,compress_level=1)
            age=float(row['age']) if row['age'] else None
            rows.append(dict(image=rel,source='GRAZPEDWRI-DX',source_archive=path.name,source_image_key=key,
                license_verified=True,patient_id=row['patient_id'],region='wrist',label=label,age_years=age,
                age_group='unknown' if age is None else 'pediatric' if age<18 else 'adult',
                original_dimensions=list(raw.shape[::-1]),pixel_spacing_mm=float(row['pixel_spacing']) if row['pixel_spacing'] else None,
                boxes=boxes if boxes or label==0 else None,boxes_complete=bool(boxes) or label==0,mask=None,
                raw_digest=hashlib.sha256(str(raw.shape).encode()+raw.dtype.str.encode()+raw.tobytes()).hexdigest(),
                staged_digest=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest(),signature=signature))
    output=out/(path.stem+'.json')
    tmp=output.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(rows=rows,counts=counts,md5=digest)))
    tmp.replace(output)
    print(path.name,dict(counts),len(rows),flush=True)

def seal(out,pilot,receipts,parts=PARTS,metadata_path=None):
    metadata={}
    if metadata_path:
        with metadata_path.open(encoding='utf-8-sig') as f:
            for item in csv.DictReader(f):
                key=hashlib.sha256(item['filestem'].encode()).hexdigest()[:24]
                exam=hashlib.sha256(f"{item['patient_id']}/{item['study_number']}".encode()).hexdigest()[:24]
                metadata[key]=dict(source_exam_key=exam,laterality=item['laterality'],
                                   projection_code=item['projection'])
    used={str(json.loads(x)['patient_id']) for x in pilot.read_text().splitlines() if x.strip()}
    exact,staged,bands=set(),set(),defaultdict(set)
    counts,excluded,archive_receipts=defaultdict(Counter),Counter(),{}
    lines=[]
    for name in parts:
        shard=json.loads((out/(Path(name).stem+'.json')).read_text())
        if shard['md5']!=receipts[name]['publisher_md5']:
            raise ValueError(f'Invalid staging receipt: {name}')
        archive_receipts[name]={key:shard[key] for key in ('md5','counts')}
        for row in shard['rows']:
            patient=row['patient_id']
            bucket=int(hashlib.sha256(f'fractureiq-v2/{patient}'.encode()).hexdigest()[:8],16)%100
            split='test' if bucket>=90 and patient not in used else 'val' if bucket>=80 else 'train'
            rd,sd,h=[row.pop(k) for k in ('raw_digest','staged_digest','signature')]
            if rd in exact or sd in staged:
                excluded['exact_duplicate']+=1
                continue
            keys=[(i,h>>(i*16)&65535) for i in range(4)]
            if any(split!=other and (h^previous).bit_count()<=2 for key in keys for previous,other in bands[key]):
                excluded['cross_split_perceptual_candidate']+=1
                continue
            exact.add(rd);staged.add(sd)
            for key in keys:
                bands[key].add((h,split))
            row.update(split=split,**metadata.get(row.get("source_image_key"),{}))
            counts[f"{split}/wrist/{row['age_group']}"].update(images=1,positive=row['label'],negative=1-row['label'],
                detection=int(row['boxes_complete']),positive_boxes=int(bool(row['boxes'])),masks=0)
            lines.append(json.dumps(row,separators=(',',':')))
    body='\n'.join(lines)+'\n'
    manifest=out/'manifest.jsonl'
    if manifest.exists() and manifest.read_text()!=body:
        raise ValueError('Manifest already sealed with different content')
    manifest.write_text(body)
    result=dict(archives=archive_receipts,groups=counts,excluded=excluded,prior_patient_groups=len(used),
                manifest_sha256=hashlib.sha256(body.encode()).hexdigest(),final_test_evaluated=False)
    (out/'eligibility.json').write_text(json.dumps(result,indent=2))
    print('sealed',len(lines),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--seal-with-pilot',type=Path)
    a=p.parse_args()
    receipts=json.loads(a.receipt.read_text())
    if a.archive:
        for filename in ('dataset.csv','folder_structure.zip'):
            verify(a.source/filename,receipts)
        stage(a.archive,a.source,a.output,receipts)
    if a.seal_with_pilot:
        seal(a.output,a.seal_with_pilot,receipts,metadata_path=a.source/"dataset.csv")

if __name__=='__main__':
    main()
