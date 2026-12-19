import json, hashlib, random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
REGIONS={'wrist','forearm','elbow'}

def read_manifest(path):
    p=Path(path).resolve(); rows=[]
    for n,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip(): continue
        r=json.loads(line); r['_line']=n
        for key in ['image','mask']:
            if r.get(key): r[key]=str((p.parent/r[key]).resolve())
        rows.append(r)
    return rows

def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(rows):
    errors=[]; hashes={}; patients={}; counts=Counter(); groups=defaultdict(Counter)
    for r in rows:
        try:
            require(r.get('source') and r.get('license_verified') is True and r.get('split') in ['train','val','test'], 'source/license/split required')
            require(r.get('region') in REGIONS and r.get('age_group') in ['adult','pediatric','unknown'], 'invalid region/age')
            require(r.get('label') in [None,0,1], 'invalid fracture label')
            require(r.get('patient_id') or r.get('official_patient_split') is True, 'patient grouping or verified official split required')
            if r.get('patient_id'):
                key=(r['source'],str(r['patient_id'])); require(patients.setdefault(key,r['split'])==r['split'], 'patient leakage')
            with open_xray(r['image']) as im:
                gray=gray8(im); size=gray.size; digest=hashlib.sha256(str(size).encode()+gray.tobytes()).hexdigest()
            require(min(size)>=32, 'image too small')
            require(digest not in hashes, 'duplicate decoded pixels'); hashes[digest]=r['split']
            if r.get('boxes') is not None:
                require(r.get('boxes_complete') is True, 'boxes must be verified exhaustive')
                require(len(r['boxes'])<=16, 'more than 16 fracture instances')
                for x1,y1,x2,y2 in r['boxes']: require(0<=x1<x2<=1 and 0<=y1<y2<=1, 'invalid box')
                require(not (r.get('label')==0 and r['boxes']) and not (r.get('label')==1 and not r['boxes']), 'box/class contradiction')
            if r.get('mask'):
                require(r.get('mask_complete', True), 'mask must be exhaustive')
                with Image.open(r['mask']) as m:
                    require(m.size==size and set(np.unique(m.convert('L'))).issubset({0,1,255}), 'mask size or values invalid')
                    require(not (r.get('label')==0 and np.any(np.array(m))) and not (r.get('label')==1 and not np.any(np.array(m))), 'mask/class contradiction')
            require(r.get('label') is not None or r.get('boxes') is not None or r.get('mask'), 'no task supervision')
            counts[r['split']]+=1; g=groups[(r['split'],r['region'],r['age_group'])]; g['images']+=1; g['class_labels']+=r.get('label') is not None; g['boxes']+=r.get('boxes') is not None; g['masks']+=bool(r.get('mask'))
        except Exception as e: errors.append({'line':r['_line'],'error':str(e)})
    return {'counts':dict(counts),'groups':{'/'.join(k):dict(v) for k,v in groups.items()},'errors':errors,'near_duplicate_review':'source adapter may screen candidates; cross-dataset review is separate'}

def dicom_image(stream):
    import pydicom
    from pydicom.errors import InvalidDicomError
    from pydicom.pixels import apply_modality_lut

    try:
        dataset = pydicom.dcmread(stream)
        width, height = int(dataset.Columns), int(dataset.Rows)
        frames = int(getattr(dataset, "NumberOfFrames", 1))
        photometric = dataset.PhotometricInterpretation
    except (InvalidDicomError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError('The DICOM header is invalid or missing image geometry.') from exc
    if (min(width, height) < 32 or width * height > 20_000_000
            or frames != 1 or photometric not in {"MONOCHROME1", "MONOCHROME2"}):
        raise ValueError("Only single-frame grayscale DICOM images are supported")
    try:
        pixels = apply_modality_lut(dataset.pixel_array, dataset).astype(np.float32)
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError('DICOM pixel data is invalid or requires an unavailable decoder.') from exc
    if pixels.shape != (height, width):
        raise ValueError('DICOM pixel data does not match the declared single-frame geometry.')
    if photometric == "MONOCHROME1":
        pixels = -pixels
    return Image.fromarray(pixels)

def open_xray(path):
    if Path(path).suffix.lower() in {".dcm", ".dicom"}:
        return dicom_image(path)
    return Image.open(path)

def gray8(im):
    # PIL convert("L") clips 16-bit radiographs; percentile window before quantization.
    if im.mode.startswith('I') or im.mode=='F':
        a=np.asarray(im,dtype=np.float32); finite=np.isfinite(a)
        if not finite.any(): raise ValueError('no finite pixels')
        lo,hi=np.percentile(a[finite],[.5,99.5]); hi=max(float(hi),float(lo)+1)
        a=np.nan_to_num((a-lo)/(hi-lo),nan=0,posinf=1,neginf=0)
        return Image.fromarray((np.clip(a,0,1)*255).astype(np.uint8))
    return im.convert('L')

def restore_box(box,size,geometry):
    """Return normalized original-image coordinates from a letterboxed box."""
    x,y,nw,nh,_,_=geometry
    return np.clip([(box[0]*size-x)/nw,(box[1]*size-y)/nh,
                    (box[2]*size-x)/nw,(box[3]*size-y)/nh],0,1).tolist()

def transform(im,size=512):
    im=gray8(im); w,h=im.size; scale=min(size/w,size/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale)); x,y=(size-nw)//2,(size-nh)//2
    canvas=Image.new('L',(size,size)); canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(x,y)); a=np.array(canvas,dtype=np.float32)/255
    z=torch.from_numpy(a).repeat(3,1,1); z=(z-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    return z,(x,y,nw,nh,w,h)

class Xrays(Dataset):
    def __init__(self,rows,size=512,augment=False): self.rows=rows; self.size=size; self.augment=augment
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; im=open_xray(r['image']); z,(x,y,nw,nh,w,h)=transform(im,self.size); im.close(); boxes=None; mask=None
        if r.get('boxes') is not None: boxes=[[(a*nw+x)/self.size,(b*nh+y)/self.size,(c*nw+x)/self.size,(d*nh+y)/self.size] for a,b,c,d in r['boxes']]
        if r.get('mask'):
            with Image.open(r['mask']) as m:
                canvas=Image.new('L',(self.size,self.size)); canvas.paste(m.convert('L').resize((nw,nh),Image.Resampling.NEAREST),(x,y)); mask=torch.from_numpy((np.array(canvas)>0).astype(np.float32))
        valid = torch.zeros((self.size,self.size), dtype=torch.bool)
        valid[y:y+nh, x:x+nw] = True
        if self.augment:
            # Small intensity-only augmentation; geometry and masks stay aligned.
            z=z*random.uniform(.95,1.05)+random.uniform(-.08,.08)
        return z,dict(label=r.get('label'),region=r['region'],boxes=boxes,boxes_complete=r.get("boxes_complete",boxes is not None),mask=mask,mask_complete=r.get("mask_complete",mask is not None),mask_valid=valid,age_group=r['age_group'],source=r['source'])

def collate(batch): return torch.stack([x for x,t in batch]),[t for x,t in batch]
