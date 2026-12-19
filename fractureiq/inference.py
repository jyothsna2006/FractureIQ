"""Frozen FractureIQ research inference. No training or clinical decisions."""
from pathlib import Path
import hashlib,json,math,threading
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from .model import FractureModel
from .data import gray8,transform,restore_box
from .regional import Classifier,Subtype
from . import v4

ROOT=Path(__file__).resolve().parents[1]
NOTICE="Academic research only. Model scores are not diagnoses or calibrated clinical risk. A negative result cannot rule out fracture. Verify every finding manually."


class PipelineTrace:
    """Record stage wall time separately from optional thumbnail creation."""

    def __init__(self, previews=False):
        self.stages = []
        self.previews = previews
        self.restart()

    def restart(self):
        self.started = perf_counter()

    def step(self, name, detail, *, status='completed', preview=None):
        stage = {'stage': name, 'status': status, 'detail': detail}
        if status == 'completed':
            stage['elapsed_ms'] = round((perf_counter() - self.started) * 1000, 2)
        if self.previews and preview is not None:
            image = preview()
            image.thumbnail((384, 384), Image.Resampling.BILINEAR)
            stage['preview'] = image
        self.stages.append(stage)
        self.restart()


def probability_image(probability):
    pixels = (np.clip(np.asarray(probability), 0, 1) * 255).round().astype(np.uint8)
    return Image.fromarray(pixels)


def proposal_image(native, rectangles):
    preview = native.convert('RGB')
    draw = ImageDraw.Draw(preview)
    for rectangle in rectangles:
        draw.rectangle(rectangle, outline='#70dedc', width=8)
    return preview


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def valid_image(im):
    if min(im.size)<32 or im.width*im.height>20_000_000:raise ValueError("Image must be at least 32 pixels per side and at most 20 megapixels.")
    return gray8(im)
def inverse_mask(prob,geom):
    a,b,nw,nh,w,h=geom
    q=prob[b:b+nh,a:a+nw]
    return F.interpolate(q[None,None].float(),size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
class Engine:
    def __init__(self,root=ROOT,device=None):
        self.root=Path(root);self.spec=json.loads((self.root/'models/manifest.json').read_text(encoding='utf-8'))
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.lock=threading.RLock(); self.models={};self.anatomy=None
    def load(self,name):
        if name in self.models:return self.models[name]
        meta=self.spec['models'][name];path=self.root/meta['file']
        if not path.is_file() or digest(path)!=meta['sha256']:raise RuntimeError('Missing or invalid model asset: '+name+'. Run git lfs pull and verify the manifest.')
        base=FractureModel(pretrained=False,variant='legacy')
        if name=='forearm_subtype':model=Subtype(base.encoder)
        elif name.endswith('_binary'):model=Classifier(base)
        elif name=='v4_roi':model=v4.RoiMask(base.encoder)
        else:model=base
        model.load_state_dict(load_file(str(path)),strict=True);model.to(self.device).eval()
        self.models[name]=model
        return model
    def clear(self):
        self.models.clear()
        if self.device.type=='cuda':torch.cuda.empty_cache()
    def proposals(self,output,geom=None,size=512,threshold=.5):
        scores=output['obj'][0].sigmoid().detach().cpu().numpy();bs=output['boxes'][0].detach().cpu().numpy()
        result=[]
        for j in np.argsort(-scores):
            if float(scores[j])<threshold:continue
            box=restore_box(bs[j].tolist(),size,geom) if geom is not None else np.clip(bs[j],0,1).tolist()
            if box[2]-box[0]<=0 or box[3]-box[1]<=0:continue
            result.append({'box':box,'score':float(scores[j])})
        return result
    @torch.inference_mode()
    def segment(self,im,return_reference=False,trace=None):
        trace = trace if trace is not None else PipelineTrace()
        trace.restart()
        im=valid_image(im)
        # Exact V4 inference recipe: native 1536 canvas for proposed ROI;
        # original staged image first downscaled to 768 before global/tile transform.
        w,h=im.size;scale=min(1536/w,1536/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        native=Image.new('L',(1536,1536));native.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),((1536-nw)//2,(1536-nh)//2))
        staged=im.copy();staged.thumbnail((768,768),Image.Resampling.LANCZOS)
        x,geom=transform(staged,768)
        trace.step('V4 canvas preparation', '1536 px proposal and ROI canvas. The global and tiled branches share a 768 px canvas.', preview=native.copy)
        det=self.load('v4_proposal_detector')
        pred=det(v4.norm(native,512)[None].to(self.device))
        bs=pred['boxes'][0].float().cpu().numpy();scores=pred['obj'][0].float().sigmoid().cpu().numpy();keep=[]
        for j in np.argsort(-scores):
            b=np.clip(bs[j],0,1).tolist()
            if b[2]-b[0]<.005 or b[3]-b[1]<.005:continue
            if keep and scores[j]<.1:continue
            if any(v4.overlap(b,k[0])>.4 for k in keep):continue
            keep.append((b,float(scores[j])))
            if len(keep)==3:break
        rects=[v4.region(b) for b,s in keep]
        trace.step('V4 region proposals', f'{len(rects)} selected internal crop regions. These regions guide mask refinement.', preview=lambda: proposal_image(native, rects))
        glob=self.load('v4_global')
        small=F.interpolate(x[None],size=(512,512),mode='bilinear',align_corners=False)
        gp=F.interpolate(v4.segforward(glob,small.to(self.device)).sigmoid()[:,None],size=(768,768),mode='bilinear',align_corners=False)[0,0].cpu()
        trace.step('Global segmentation', 'One 512 px forward pass, resampled to the shared canvas. Bright pixels show higher output scores.', preview=lambda: probability_image(gp))
        tile=self.load('v4_tile')
        pos=[(a,b) for a in range(0,385,192) for b in range(0,385,192)]
        tiles=torch.stack([x[:,a:a+384,b:b+384] for a,b in pos])
        # Same model computations, smaller batch to fit low-memory devices.
        pp=torch.cat([v4.segforward(tile,t.to(self.device)).sigmoid().cpu() for t in tiles.split(2)])
        win=torch.hann_window(384,periodic=False).clamp_min(.1);weight=win[:,None]*win[None,:]
        total=torch.zeros(768,768);denom=torch.zeros_like(total)
        for (a,b),q in zip(pos,pp):total[a:a+384,b:b+384]+=q*weight;denom[a:a+384,b:b+384]+=weight
        tiled=total/denom.clamp_min(1e-6)
        trace.step('Tiled segmentation', 'Nine overlapping 384 px tiles, stitched with Hann weights.', preview=lambda: probability_image(tiled))
        z=(gp+tiled)*.5
        trace.step('Global and tile fusion', 'Equal average of the two score maps.', preview=lambda: probability_image(z))
        local=torch.zeros_like(z);seen=torch.zeros_like(z,dtype=torch.bool)
        if rects:
            roi=self.load('v4_roi')
            xs=torch.stack([v4.norm(native.crop(rect),512) for rect in rects])
            pp=torch.cat([roi(t.to(self.device)).sigmoid().cpu() for t in xs.split(2)])
            for (a,b,c,d),p in zip(rects,pp):
                a,b,c,d=a//2,b//2,(c+1)//2,(d+1)//2
                q=F.interpolate(p[None,None],size=(d-b,c-a),mode='bilinear',align_corners=False)[0,0]
                local[b:d,a:c]=torch.maximum(local[b:d,a:c],q);seen[b:d,a:c]=True
            trace.step('ROI refinement', f'{len(rects)} local crops scored and projected onto the 768 px canvas. Uncovered pixels appear black.', preview=lambda: probability_image(local))
        else:
            trace.step('ROI refinement', 'No proposal met the crop selection rule.', status='skipped')
        fused=torch.where(seen,.65*local+.35*z,z)
        if not torch.isfinite(fused).all():
            raise RuntimeError('V4 produced non-finite scores.')
        trace.step('ROI fusion', 'Within proposed regions: 65% local and 35% global/tiled. Outside regions: global/tiled scores.', preview=lambda: probability_image(fused))
        if return_reference:return fused,geom
        a,b,nw,nh,_,_=geom
        restored=inverse_mask(fused,(a,b,nw,nh,w,h))
        trace.step('Coordinate restoration', f'Removed letterbox padding and resampled scores to {w} × {h} px.')
        return restored
    def flexray(self,im):
        im=valid_image(im)
        w,h=im.size;side=max(h,w);a,b=(side-w)//2,(side-h)//2
        if side * side > 20_000_000:
            raise ValueError('FleXray requires a padded square of at most 20 megapixels. Crop the input or turn off FleXray anatomy.')
        import onnxruntime as ort,cv2
        spec=self.spec['flexray'];path=self.root/spec['local_relative_path']
        if self.anatomy is None:
            if not path.is_file() or digest(path)!=spec['sha256']:raise RuntimeError('FleXray optional weights missing. Run scripts/fetch_flexray.py after reviewing its research-use terms.')
            options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
            self.anatomy=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        x=np.asarray(im,dtype=np.float32);lo,hi=np.percentile(x,[.5,99.5]);x=np.clip((x-lo)/max(hi-lo,1e-8),0,1)
        pad=np.zeros((side,side),np.float32);pad[b:b+h,a:a+w]=x
        inp=cv2.resize(pad,(256,256),interpolation=cv2.INTER_LINEAR)
        z=self.anatomy.run(None,{self.anatomy.get_inputs()[0].name:inp[None,None]})[0].astype(np.float32)
        if z.shape!=(1,61,256,256) or not np.isfinite(z).all() or z.min()<-1e-4 or z.max()>1.0001:raise RuntimeError('Invalid FleXray probabilities')
        names=spec['label_schema']['label_names'];out={}
        for name in ['humeri','radii','ulnae','carpals','metacarpals','phalanges']:
            p=cv2.resize(z[0,names.index(name)],(side,side),interpolation=cv2.INTER_LINEAR)[b:b+h,a:a+w]
            out[name]=(p>=.5).astype(np.uint8)
        return out
    @torch.inference_mode()
    def analyze(self,im,region,second=None,segmentation=False,anatomy=False,pediatric=False,confirmed_positive=False,intermediates=False):
        if region not in ['wrist','forearm','elbow']:raise ValueError('Choose wrist, forearm, or elbow explicitly.')
        trace=PipelineTrace(intermediates)
        im=valid_image(im);second=valid_image(second) if second is not None else None
        trace.step('Input validation',f'{im.width} × {im.height} px grayscale, selected region: {region}.')
        result={'region':region,'notice':NOTICE,'clinical_release':False,'image_size':list(im.size),'device':str(self.device),'findings':{},'warnings':[],'boxes':[],'pipeline':trace.stages,'detector_status':'not_applicable','classification_status':'not_applicable'}
        with self.lock:
            # Avoid keeping every architecture loaded on a 4GB GPU across requests.
            self.clear()
            try:
                trace.restart()
                if region != 'wrist' or pediatric:
                    x,geom=transform(im,512)
                    result['preprocessed']=(torch.clamp(x[0]*.229+.485,0,1)*255).round().to(torch.uint8).numpy()
                    result['preprocessing']={'input_size':[512,512],'geometry':list(geom),'method':'aspect-preserving grayscale letterbox; ImageNet channel normalization'}
                    x=x[None].to(self.device)
                    trace.step('Regional preprocessing', '512 × 512 grayscale letterbox and ImageNet normalization. The input layer shows pixels before normalization.')
                else:
                    trace.step('Regional preprocessing', 'The regional model is outside the confirmed scope.', status='skipped')
                if region=='wrist':
                    if not pediatric:
                        result['detector_status']='skipped_scope';result['classification_status']='skipped_scope'
                        trace.step('Wrist classification and detection','Pediatric research case was not confirmed.', status='skipped')
                        result['warnings'].append('Wrist model evaluated on pediatric cases only; select pediatric research case to enable.')
                    else:
                        o=self.load('wrist_joint')(x);prob=float(o['cls'][0].sigmoid().cpu());t=self.spec['models']['wrist_joint']['metadata']['classification_threshold']
                        result['findings']['fracture_classification']={'score':prob,'threshold':t,'model_positive':prob>=t,'scope':'pediatric wrist holdout'}
                        trace.step('Wrist joint forward pass and classification', 'One forward pass computes both the classifier and detection outputs.')
                        result['boxes']=self.proposals(o,geom)
                        result['detector_status']='executed';result['classification_status']='executed'
                        trace.step('Wrist detection postprocessing', f'{len(result["boxes"])} candidates at the frozen display threshold. Restored boxes to the original image.')
                elif region=='elbow':
                    prob=float(self.load('elbow_binary')(x)[0].sigmoid().cpu())
                    result['findings']['fracture_classification']={'score':prob,'threshold':.5,'model_positive':prob>=.5,'scope':'elbow development only'}
                    trace.step('Elbow classification', 'Separate development classifier with a 0.5 threshold.')
                    result['boxes']=self.proposals(self.load('elbow_detector')(x),geom)
                    result['detector_status']='executed';result['classification_status']='executed'
                    trace.step('Elbow detection', f'Separate development detector. {len(result["boxes"])} candidates restored to original coordinates.')
                else:
                    prob=float(self.load('radius_ulna_binary')(x)[0].sigmoid().cpu())
                    result['findings']['fracture_classification']={'score':prob,'threshold':.5,'model_positive':prob>=.5,'scope':'radius/ulna development only; no validated full-forearm coverage'}
                    result['classification_status']='executed'
                    trace.step('Forearm classification', 'Radius/ulna development classifier.')
                    trace.step('Forearm detection', 'No qualified forearm localization detector.', status='skipped')
                    if second is not None and confirmed_positive:
                        a,_=transform(im,384);b,_=transform(second,384)
                        probs=self.load('forearm_subtype')(torch.stack([a,b])[None].to(self.device)).softmax(-1)[0].cpu().tolist()
                        names=['proximal','midshaft','distal']
                        result['findings']['fracture_subtype']={'class':names[int(np.argmax(probs))],'scores':dict(zip(names,probs)),'scope':'confirmed-positive ordered paired views; development only'}
                        trace.step('Forearm paired subtype', 'Ordered 384 px views with manually confirmed fracture. Development model.')
                    else:
                        trace.step('Forearm paired subtype', 'Requires two ordered views and manually confirmed fracture.', status='skipped')
                        result['warnings'].append('Subtype requires the original ordered two-view protocol and a manually confirmed fracture. No forearm localization detector is qualified.')
                if result['detector_status'] == 'executed':
                    result['warnings'].append('Displayed detection candidates use object score >=0.5. Review location and boundaries manually.')
                if segmentation:
                    p=self.segment(im,trace=trace);result['mask']=(p>=.5).astype(np.uint8)
                    foreground = int(result['mask'].sum())
                    trace.step('Mask threshold', f'Frozen threshold 0.5 on the restored score map. {foreground} foreground pixels.')
                    result['findings']['segmentation']={'model':'V4','threshold':.5,'scope':'experimental mixed-anatomy model; comparative Dice 41.44%; positive-only evaluation','foreground_pixels':foreground}
                else:trace.step('V4 fracture segmentation','Disabled for this run.', status='skipped')
                if anatomy:
                    result['anatomy_masks']=self.flexray(im)
                    result['warnings'].append('FleXray labels represent anatomical bones, not fracture masks; accuracy is unverified for measurements.')
                    trace.step('FleXray anatomy', 'Experimental bone masks. Output geometry restored to the input view.')
                else:trace.step('FleXray anatomy','Disabled for this run.', status='skipped')
                return result
            finally:self.clear()
