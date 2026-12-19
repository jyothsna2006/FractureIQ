"""Release smoke test. Synthetic inputs and existing development samples only; no training."""
import argparse,base64,hashlib,io,json,subprocess,sys,threading,time,urllib.request,urllib.error,zipfile
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,torch
from fractureiq.inference import Engine,ROOT,digest
from fractureiq.app import read_image,analyze_request
from fractureiq.data import transform
def main():
    p=argparse.ArgumentParser();p.add_argument('--research-root',type=Path,required=True);p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--report', type=Path, default=ROOT/'reports'/'release_smoke_test.json')
    a=p.parse_args()
    r=a.research_root;engine=Engine(device=a.device);torch.set_num_threads(3)
    report={'status':'running','device':a.device,'clinical_release':False,'tests':{},'no_training':True,'publisher_test_reopened':False}
    dest=a.report
    def record(name,value):
        report['tests'][name]=value;dest.write_text(json.dumps(report,indent=2));print(name,value,flush=True)
    im=Image.new('L',(384,512),30);d=ImageDraw.Draw(im);d.rectangle((120,20,170,490),fill=170);d.rectangle((200,20,230,490),fill=155);d.line((120,250,170,260),fill=80,width=3)
    try:
        for name,asset in engine.spec['models'].items():
            path=ROOT/asset['file'];assert digest(path)==asset['sha256'];assert path.stat().st_size==asset['bytes']
        record('model_checksums',{'verified':len(engine.spec['models']),'passed':True})
        for region in ['wrist','elbow','forearm']:
            o=engine.analyze(im,region,second=im if region=='forearm' else None,pediatric=region=='wrist',confirmed_positive=region=='forearm')
            score=o['findings']['fracture_classification']['score'];assert 0<=score<=1
            assert all(0<=x<=1 for b in o['boxes'] for x in b['box'])
            if region=='forearm':assert abs(sum(o['findings']['fracture_subtype']['scores'].values())-1)<1e-5
            record(region+'_inference',{'finite_score':True,'boxes_in_bounds':True,'subtype_checked':region=='forearm','synthetic_input':True,'passed':True})
        o=engine.analyze(im,'wrist');assert not o['findings'].get('fracture_classification')
        o=engine.analyze(im,'forearm',second=im,confirmed_positive=False);assert 'fracture_subtype' not in o['findings']
        record('scope_guards',{'adult_wrist_blocked':True,'unconfirmed_forearm_subtype_blocked':True,'passed':True})
        # A synthetic DICOM with explicit pixel geometry. No actual medical record.
        from pydicom.dataset import Dataset,FileDataset,FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian,SecondaryCaptureImageStorage,generate_uid
        meta=FileMetaDataset();meta.TransferSyntaxUID=ExplicitVRLittleEndian;meta.MediaStorageSOPClassUID=SecondaryCaptureImageStorage;meta.MediaStorageSOPInstanceUID=generate_uid();meta.ImplementationClassUID=generate_uid()
        ds=FileDataset(None,{},file_meta=meta,preamble=b'\0'*128);ds.SOPClassUID=meta.MediaStorageSOPClassUID;ds.SOPInstanceUID=meta.MediaStorageSOPInstanceUID;ds.Rows=64;ds.Columns=96;ds.SamplesPerPixel=1;ds.PhotometricInterpretation='MONOCHROME2';ds.BitsAllocated=16;ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=0;ds.PixelData=np.arange(64*96,dtype=np.uint16).tobytes()
        b=io.BytesIO();ds.save_as(b,enforce_file_format=True);decoded=read_image(b.getvalue(),'synthetic.dcm');assert decoded.size==(96,64)
        record('dicom_decode',{'synthetic_16bit':True,'size':[96,64],'passed':True})
        # Confirm frozen V4 implementation on the exact development cohort, not test.
        rows=[json.loads(x) for x in (r/'fracatlas_audit/seg_cohort/manifest.jsonl').read_text().splitlines()]
        rows=[v for v in rows if v['split']=='val'];assert len(rows)==37
        folder=r/'fracatlas_audit/seg_cohort';dice=[]
        with zipfile.ZipFile(r/'fracatlas_audit/FracAtlas.zip') as z:
            for row in rows:
                with Image.open(io.BytesIO(z.read('FracAtlas/images/Fractured/'+row['source_image']))) as native:
                    pred,geom=engine.segment(native,return_reference=True)
                with Image.open(folder/row['mask']) as sm:
                    a0,b0,nw,nh,_,_=geom;canvas=Image.new('L',(768,768));canvas.paste(sm.resize((nw,nh),Image.Resampling.NEAREST),(a0,b0))
                valid=torch.zeros((768,768),dtype=torch.bool);valid[b0:b0+nh,a0:a0+nw]=True
                pp=(pred>=.5)&valid;gt=torch.from_numpy((np.array(canvas)>0))&valid;dice.append(float(2*(pp&gt).sum()/max(1,int(pp.sum()+gt.sum()))))
                if len(dice)%10==0:print('V4 development parity',len(dice),'/',len(rows),flush=True)
        got=float(np.mean(dice));expected=.456803468509099;assert abs(got-expected)<=.015,(got,expected)
        engine.clear();record('v4_development_parity',{'n':len(rows),'dice':got,'historical_dice':expected,'passed':True,'not_new_holdout':True})
        o=engine.analyze(im,'elbow',segmentation=True,anatomy=True);assert o['mask'].shape==(512,384) and set(np.unique(o['mask']))<={0,1}
        assert len(o['anatomy_masks'])==6 and all(v.shape==(512,384) for v in o['anatomy_masks'].values())
        record('segmentation_and_anatomy',{'restored_original_dimensions':True,'binary_masks':True,'anatomy_labels':6,'synthetic_input':True,'passed':True})
        # Launch actual local HTTP server and verify request routing and security controls.
        port=8769
        server=subprocess.Popen([sys.executable,'-m','fractureiq.app','--device',a.device,'serve','--port',str(port)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        base=f'http://127.0.0.1:{port}'
        try:
            for _ in range(60):
                try:
                    with urllib.request.urlopen(base+'/health',timeout=2) as f:health=json.load(f)
                    break
                except OSError:time.sleep(.5)
            else:raise RuntimeError('Server startup failed')
            assert health['models']==9 and not health['clinical_release']
            with urllib.request.urlopen(base,timeout=5) as f:assert b'FractureIQ' in f.read()
            for asset in ['/app.js','/styles.css']:
                with urllib.request.urlopen(base+asset,timeout=5) as f:assert f.status==200 and len(f.read())>200
            buf=io.BytesIO();im.save(buf,format='PNG')
            body=json.dumps({'image':{'name':'synthetic.png','base64':base64.b64encode(buf.getvalue()).decode()},'region':'elbow','segmentation':True}).encode()
            req=urllib.request.Request(base+'/analyze',body,{'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=120) as f:out=json.load(f)
            assert out['mask_png'] and out['preview_png'] and out['image_size']==[384,512] and not out['clinical_release']
            bad=urllib.request.Request(base+'/analyze',body,{'Content-Type':'application/json','Origin':'https://example.invalid'})
            try:urllib.request.urlopen(bad,timeout=5);raise AssertionError('Cross-origin request unexpectedly accepted')
            except urllib.error.HTTPError as e:assert e.code==403
            record('http_inference',{'health':True,'static_ui':True,'real_model_endpoint':True,'cross_origin_blocked':True,'passed':True})
        finally:server.terminate();server.wait(timeout=15)
        report['status']='passed'
    except Exception as e:report.update(status='failed',error=repr(e));raise
    finally:engine.clear();dest.write_text(json.dumps(report,indent=2))
    print('RELEASE SMOKE PASSED',flush=True)
if __name__=='__main__':main()
