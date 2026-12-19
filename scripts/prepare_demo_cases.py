"""Build a local-only demo library from the existing public archives."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw


SOURCES = {
    'GRAZPEDWRI-DX': 'https://doi.org/10.6084/m9.figshare.14825193',
    'OrthoFrac-XR': 'https://doi.org/10.6084/m9.figshare.32021085',
    'PediURF': 'https://doi.org/10.6084/m9.figshare.29998954.v2',
    'FracAtlas': 'https://doi.org/10.6084/m9.figshare.22363012',
}


def rows(archive, name):
    return list(csv.DictReader(archive.read(name).decode('utf-8-sig').splitlines()))


def source_image(archive, name):
    blob = archive.read(name)
    with Image.open(io.BytesIO(blob)) as im:
        assert min(im.size) >= 32 and im.width * im.height <= 20_000_000
        assert im.getexif().get(274, 1) == 1
        return blob, im.size


def boxes_normalized(boxes, size):
    w, h = size
    out = [[max(0,x/w),max(0,y/h),min(1,x1/w),min(1,y1/h)] for x,y,x1,y1 in boxes]
    assert all(0 <= a < c <= 1 and 0 <= b < d <= 1 for a,b,c,d in out)
    return out


class Library:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cases = []
        self.private_receipt = []

    def add(self, key, title, region, dataset, age, case_label, view_sources, *, pediatric=False,
            subtype=None, view_labels=None, source_note=None):
        views, source_rows = [], []
        for index, (archive, member, label, boxes, polygons) in enumerate(view_sources):
            blob, size = source_image(archive, member)
            extension = Path(member).suffix.lower()
            image_name = key + '-' + str(index+1) + extension
            (self.folder/image_name).write_bytes(blob)
            ref_mask = None
            if polygons is not None:
                ref_mask = key + '-' + str(index+1) + '-reference.png'
                mask = Image.new('L', size)
                draw = ImageDraw.Draw(mask)
                for polygon in polygons:
                    draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=255)
                mask.save(self.folder/ref_mask)
            thumbnail = None
            if index == 0:
                thumbnail = key + '-thumb.jpg'
                with Image.open(io.BytesIO(blob)) as raw:
                    if raw.mode.startswith('I') or raw.mode == 'F':
                        data = np.asarray(raw,dtype=np.float32)
                        low,high = np.percentile(data,(.5,99.5))
                        gray = Image.fromarray((255*np.clip((data-low)/max(high-low,1),0,1)).astype(np.uint8))
                    else:
                        gray = raw.convert('L')
                    gray.thumbnail((160,160),Image.Resampling.LANCZOS)
                    gray.save(self.folder/thumbnail,quality=84)
            views.append({'image':image_name, 'label':label, 'view_title':view_labels[index] if view_labels else 'Single view',
                          'boxes':boxes_normalized(boxes,size) if boxes is not None else None,
                          'reference_mask':ref_mask, 'thumbnail':thumbnail, 'size':list(size)})
            source_rows.append({'archive':Path(archive.filename).name,'member':member,'sha256':hashlib.sha256(blob).hexdigest()})
        self.cases.append({'id':key,'title':title,'region':region,'dataset':dataset,'source_url':SOURCES[dataset],
                           'license':'CC BY 4.0','age_note':age,'case_label':case_label,'pediatric_wrist':pediatric,
                           'paired_subtype':subtype,'source_note':source_note,'views':views})
        self.private_receipt.append({'case':key,'views':source_rows})


def graz(library, labels, image_archives):
    locations = {Path(name).name:archive for archive in image_archives for name in archive.namelist() if name.endswith('.png')}
    patients = defaultdict(list)
    for member in labels.namelist():
        if not member.startswith('pascalvoc/') or not member.endswith('.xml'):
            continue
        filename = Path(member).stem + '.png'
        if filename not in locations:
            continue
        age = re.search(r'_[MF](\d{3})\.png$', filename)
        if not age or not 3 <= int(age[1]) <= 17:
            continue
        objects = ET.fromstring(labels.read(member)).findall('object')
        boxes = []
        findings = set()
        for obj in objects:
            kind = obj.findtext('name','').strip().lower()
            findings.add(kind)
            if kind == 'fracture':
                boxes.append([float(obj.findtext('bndbox/'+key)) for key in ('xmin','ymin','xmax','ymax')])
        patients[filename.split('_')[0]].append((filename,int(age[1]),boxes,findings))
    used = set()
    screens = [(True,3,8,1),(True,9,11,1),(True,12,14,2),(True,15,17,1),(False,3,11,0),(False,12,17,0)]
    for index,(positive,low,high,minimum) in enumerate(screens,1):
        options = []
        for patient, candidates in patients.items():
            if patient in used or (not positive and any(item[2] for item in candidates)):
                continue
            for name,age,boxes,findings in candidates:
                if low <= age <= high and len(boxes)>=minimum and bool(boxes)==positive and not findings.intersection({'cast','metal'}):
                    rank=hashlib.sha256(('FractureIQ review 1 '+name).encode()).hexdigest()
                    options.append((rank,patient,name,age,boxes))
        for _,patient,name,age,boxes in sorted(options):
            archive = locations[name]
            try:
                _,size=source_image(archive,name)
                boxes_normalized(boxes,size)
            except (OSError,AssertionError):
                continue
            used.add(patient)
            label = f'{len(boxes)} publisher fracture box' + ('es' if len(boxes)>1 else '') if boxes else 'No publisher fracture annotation'
            title = 'Pediatric wrist · ' + ('multiple fracture boxes' if len(boxes)>1 else 'fracture' if positive else 'no fracture annotated')
            library.add(f'wrist-{index:02d}',title,'wrist','GRAZPEDWRI-DX',f'Pediatric · age {age} in publisher filename',label,
                        [(archive,name,label,boxes,None)],pediatric=True,source_note='Publisher PASCAL VOC boxes. No reference fracture mask.')
            break
        else:
            raise RuntimeError('Insufficient GRAZ cases')


def ortho(library, archive, research):
    metadata = {r['id']:r for r in rows(archive,'OrthoFrac-XR/Bone_metadata.csv')}
    split = [json.loads(line) for line in (research/'regional_data_audit/ortho_cohort/manifest.jsonl').read_text().splitlines()]
    members = {Path(n).stem:n for n in archive.namelist() if n.lower().endswith('.jpg')}
    for index,(region,age,label) in enumerate([('elbow','pediatric',1),('elbow','adult',1),('elbow','adult',0),('forearm','adult',0)],1):
        bones = {'elbow'} if region=='elbow' else {'radius','ulna'}
        candidates = [r for r in split if r['split']=='val' and r['age_group']==age and r['label']==label and r['bone_type'] in bones
                      and metadata[r['source_id']]['fracture_type'] in {'distal','proximal','non_fracture'}]
        assert candidates
        for item in candidates:
            ref=metadata[item['source_id']]
            source=members[ref['id']]
            try:
                source_image(archive,source)
            except (OSError,AssertionError):
                continue
            classification = 'No fracture in source label' if label==0 else ref['fracture_type'].capitalize() + ' fracture'
            library.add(f'ortho-{index:02d}',f'{age.capitalize()} {region} · {classification.lower()}',region,'OrthoFrac-XR',
                        f'{age.capitalize()} · age {int(ref["age"])} in publisher metadata',classification,
                        [(archive,source,classification,None,None)],
                        source_note='Image-level publisher reference. No box, pixel mask, or paired subtype reference.')
            break
        else:
            raise RuntimeError('No acceptable OrthoFrac image')


def pediurf(library, archive):
    pairs=defaultdict(dict)
    for member in archive.namelist():
        path=Path(member)
        if len(path.parts)==5 and path.parts[1]=='train' and path.name in ('front.jpg','side.jpg'):
            pairs[(path.parts[2],path.parts[3])][path.stem]=member
    for kind in ('proximal','midshaft','distal'):
        options=[(group,views) for group,views in pairs.items() if kind in re.sub('[ -]','',group[0].lower()) and set(views)=={'front','side'}]
        ranked = sorted(options,key=lambda item:hashlib.sha256(('FractureIQ review 1 '+item[0][1]).encode()).hexdigest())
        # The first midshaft pair had a burned-in acquisition timestamp.
        for group,views in ranked[1 if kind == 'midshaft' else 0:]:
            try:
                for source in views.values():
                    source_image(archive,source)
            except (OSError,AssertionError):
                continue
            label = f'{kind.capitalize()} fracture · study-level label'
            library.add(f'pair-{kind}',f'Pediatric forearm · {kind} pair','forearm','PediURF','Pediatric source cohort · exact age unavailable',label,
                        [(archive,views[view],'Fracture study; visibility on this view is unverified',None,None) for view in ('front','side')],
                        subtype=kind,view_labels=['Front (AP)','Side (lateral)'],
                        source_note='Publisher training folders. Reference applies to the ordered pair. No view-level visibility, box or mask reference.')
            break
        else:
            raise RuntimeError('Insufficient paired views')


def fracatlas(library, archive, research):
    meta={r['image_id']:r for r in rows(archive,'FracAtlas/dataset.csv')}
    coco=json.loads(archive.read('FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'))
    images={Path(r['file_name']).name:r for r in coco['images']}
    annotations=defaultdict(list)
    for record in coco['annotations']:
        annotations[record['image_id']].append(record)
    research2=research/'segmentation_research_20261206'
    protocol=json.loads((research2/'resolution_768/protocol.json').read_text())
    prior=json.loads((research2/'v4_frozen_reference/comparison.json').read_text())['frozen_v4_positive_reference512']
    evidence={r['id']:r for r in prior['per_image']}
    def hand(name):
        r=meta[name]
        return r['hand']=='1' and all(r[k]=='0' for k in ['leg','hip','shoulder','mixed','hardware','multiscan'])
    candidates=[name for name in protocol['development_ids'] if hand(name)]
    selected=[min(candidates,key=lambda name:(evidence[name]['dice'],name)),
              max(candidates,key=lambda name:(evidence[name]['dice'],name))]
    middle=sorted((n for n in candidates if n not in selected and .25 < evidence[n]['dice'] < .65),key=lambda name:(abs(evidence[name]['dice']-.5),name))
    selected+=[middle[0],protocol['negative_development_ids'][0]]
    for i,name in enumerate(selected,1):
        positive=i<4
        member=f"FracAtlas/images/{'Fractured' if positive else 'Non_fractured'}/{name}"
        _,size=source_image(archive,member)
        linked=images.get(name)
        records=annotations[linked['id']] if linked else []
        assert bool(records)==positive
        if linked:
            assert size==(linked['width'],linked['height'])
        boxes=[[x,y,x+w,y+h] for x,y,w,h in [r['bbox'] for r in records]]
        polygons=[poly for record in records for poly in record['segmentation']]
        assert all(isinstance(poly,list) and len(poly)%2==0 for poly in polygons)
        label='Publisher fracture box and mask' if positive else 'Publisher negative · no fracture annotation'
        library.add(f'v4-{i:02d}',f'Hand/wrist · {"annotated fracture" if positive else "negative control"}','wrist','FracAtlas',
                    'Age unavailable · pediatric wrist classifier and detector skipped',label,
                    [(archive,member,label,boxes,polygons)],source_note='Hand-flagged publisher images from previously used V4 development pools. COCO polygons rasterized locally.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research',type=Path,required=True)
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    library=Library(args.library)
    with ExitStack() as stack:
        def archive(path):
            return stack.enter_context(zipfile.ZipFile(path))
        graz(library,archive(args.archives/'graz-labels.zip'),
             [archive(args.archives/f'graz-images-part{i}.zip') for i in range(1,5)])
        ortho(library,archive(args.research/'regional_data_audit/OrthoFrac-XR.zip'),args.research)
        pediurf(library,archive(args.archives/'PediURF.zip'))
        fracatlas(library,archive(args.research/'fracatlas_audit/FracAtlas.zip'),args.research)
    assert len(library.cases)==17 and sum(len(c['views']) for c in library.cases)==20
    (args.library/'library.json').write_text(json.dumps(library.cases,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    args.receipt.write_text(json.dumps(library.private_receipt,indent=2)+'\n',encoding='utf-8')
    print('Prepared',len(library.cases),'cases / 20 views')


if __name__=='__main__':
    main()
