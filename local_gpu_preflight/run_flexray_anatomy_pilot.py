"""FleXray anatomy-only feasibility check, no fracture-mask claims or evaluation holdout."""
from pathlib import Path
import csv,hashlib,io,json,os,sys,zipfile,shutil
import numpy as np
from PIL import Image
from huggingface_hub import HfApi,hf_hub_download
project=Path(__file__).resolve().parent.parent
D=project/'segmentation_data_expansion'
cache=D/'flexray_anatomy_model';cache.mkdir(exist_ok=True)
report={'status':'running','scope':'anatomical masks only, training images only, research use; CC-BY-NC-4.0 weights; no quantitative anatomical ground truth'}
def save():
    p=D/'flexray_anatomy_pilot.tmp';p.write_text(json.dumps(report,indent=2));p.replace(D/'flexray_anatomy_pilot.json')
save()
try:
    repo='VictorButoi/flexray';rev='6b63ddf09cfdff99aea494e3738cf243a4e22cdb';prefix='members/flux0375/'
    m=HfApi().model_info(repo,revision=rev,files_metadata=True);assert m.sha==rev
    files=[s for s in m.siblings if s.rfilename.startswith(prefix)]
    onnx=[s for s in files if s.rfilename.endswith('.onnx')];assert len(onnx)==1
    report.update(repository=repo,revision=rev,flagship=prefix,onnx_file=onnx[0].rfilename,expected_bytes=onnx[0].size);save()
    def fetch(name):return Path(hf_hub_download(repo,name,revision=rev,local_dir=str(cache)))
    pre=json.loads(fetch(prefix+'preprocessing.json').read_text());schema=json.loads(fetch(prefix+'label_schema.json').read_text())
    assert pre['color_mode']=='grayscale' and pre['image_size']==[256,256] and pre['pad_to_square'] and pre['normalization']['scheme']=='percentile_minmax'
    labels=schema['label_names'];wanted=['humeri','radii','ulnae','carpals','metacarpals','phalanges'];assert all(n in labels for n in wanted)
    report.update(status='downloading',labels=wanted,model_resolution=256);save()
    path=fetch(onnx[0].rfilename);assert path.stat().st_size==onnx[0].size
    digest=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    lfs=getattr(onnx[0],'lfs',None)
    expected=getattr(lfs,'sha256',None) if lfs else None
    if expected:assert digest==expected
    report.update(status='loading',sha256=digest,remote_lfs_sha256_verified=bool(expected));save()
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    sess=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    inp=sess.get_inputs()[0];out=sess.get_outputs()[0]
    report.update(status='inference',input_shape=inp.shape,input_type=inp.type,output_shape=out.shape,providers=sess.get_providers());save()
    print('FLEXRAY LOADED',inp.shape,inp.type,out.shape,flush=True)
    eq=json.loads((project/'local_gpu_preflight/equal_epoch_metrics.json').read_text());ids=eq['split']['train_nested']['128']
    manifest={r['source_image']:r for r in [json.loads(x) for x in (project/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines()] if r['split']=='train'}
    sample=[n for n in ids if manifest[n]['hand']][:6];assert len(sample)==6
    results=[]
    with zipfile.ZipFile(project/'fracatlas_audit/FracAtlas.zip') as z:
        for name in sample:
            im=Image.open(io.BytesIO(z.read('FracAtlas/images/Fractured/'+name))).convert('L')
            x=np.asarray(im,dtype=np.float32);lo,hi=np.percentile(x,[.5,99.5]);x=np.clip((x-lo)/max(hi-lo,1e-8),0,1)
            h,w=x.shape;side=max(h,w);pad=np.zeros((side,side),np.float32);a,b=(side-w)//2,(side-h)//2;pad[b:b+h,a:a+w]=x
            x=np.array(Image.fromarray(pad).resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)
            dtype=np.float16 if inp.type=='tensor(float16)' else np.float32
            pred=sess.run(None,{inp.name:x[None,None].astype(dtype)})[0].astype(np.float32)
            assert pred.shape==(1,len(labels),256,256) and np.isfinite(pred).all(),pred.shape
            # The official bundle output is raw logits; apply independent sigmoid.
            probs=1/(1+np.exp(-np.clip(pred[0],-40,40)))
            counts={n:int((probs[labels.index(n)]>=.5).sum()) for n in wanted}
            results.append({'source_image':name,'anatomical_mask_pixels':counts,'radius_or_ulna_detected':bool(counts['radii'] or counts['ulnae'])})
            report['cases']=results;save();print('FLEXRAY',name,counts,flush=True)
    report.update(status='completed',n_cases=len(results),nonempty_radius_ulna=sum(r['radius_or_ulna_detected'] for r in results),decision='technical feasibility only; require bone annotation benchmark before measurements');save()
except Exception as e:report.update(status='failed',error=repr(e));save();raise
