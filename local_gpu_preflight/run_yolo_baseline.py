"""Independent standard YOLO segmentation reference; same selection cohort, no holdout."""
from pathlib import Path
import os,sys,json,subprocess,time,shutil,importlib.util
ROOT=Path(__file__).resolve().parent;D=ROOT.parent/'segmentation_data_expansion'
TMP=D/'temporary_yolo_baseline';PKG=TMP/'packages'; TMP.mkdir(exist_ok=True)
report={'status':'preparing','scope':'same 128/24 development cohort; no holdout; COCO initialization and instance loss differ from semantic models'}
def receipt():
    q=D/'yolo_baseline.tmp';q.write_text(json.dumps(report,indent=2));q.replace(D/'yolo_baseline.json')
receipt()
try:
    # Wait for actual DINO pilot terminal receipt before using GPU.
    while True:
        f=D/'dinov2_pilot.json'
        if f.exists():
            m=json.loads(f.read_text())
            if m['status'] in ('completed','completed_with_errors','failed'):break
        time.sleep(15)
    report['status']='installing_isolated_dependencies';receipt()
    sys.path.append(str(PKG))
    def pip(*args):
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--target',str(PKG),'--no-deps',*args],check=True)
        importlib.invalidate_caches()
    required=[('torchvision','torchvision==0.23.0'),('ultralytics','ultralytics==8.3.203'),('thop','ultralytics-thop==2.0.18')]
    for mod,pkg in required:
        if importlib.util.find_spec(mod) is None:
            if mod=='torchvision':pip('--index-url','https://download.pytorch.org/whl/cu128',pkg)
            else:pip(pkg)
    for mod,pkg in [('matplotlib','matplotlib'),('psutil','psutil'),('polars','polars'),('requests','requests'),('yaml','pyyaml'),('pandas','pandas'),('seaborn','seaborn')]:
        if importlib.util.find_spec(mod) is None:
            subprocess.run([sys.executable,'-m','pip','install','--target',str(PKG),pkg],check=True)
            importlib.invalidate_caches()
    import torch,torchvision
    print('Torch',torch.__version__,'torchvision',torchvision.__version__,flush=True)
    assert torch.cuda.is_available()
    b=torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]],device='cuda')
    assert torchvision.ops.nms(b,torch.tensor([.9,.8],device='cuda'),.5).numel()==1
    print('CUDA NMS verified',flush=True)
    # Import known local staging code, keeping baseline receipt separate from prior metrics.
    p=ROOT/'run_teacher_student.py';s=p.read_text(encoding='utf-8')
    prefix=s[:s.rindex('\ntry:\n    scaling=')].replace("'teacher_student.tmp'","'yolo_helper.tmp'").replace("'teacher_student.json'","'yolo_helper.json'")
    saved=report
    exec(compile(prefix,str(p),'exec'))
    report=saved
    import cv2,yaml
    from ultralytics import YOLO
    os.chdir(TMP);os.environ['YOLO_CONFIG_DIR']=str(TMP/'config')
    sca=json.loads((ROOT/'equal_epoch_metrics.json').read_text());gen=json.loads((ROOT/'generalization_metrics.json').read_text())
    ids=sca['split']['train_nested']['128'];dev_ids=gen['split']['selection_dev'];assert len(ids)==128 and len(dev_ids)==24 and not set(ids)&set(dev_ids)
    dataset=TMP/'dataset'
    for split,keys in [('train',ids),('val',dev_ids)]:
        for k in ['images','labels']:(dataset/k/split).mkdir(parents=True,exist_ok=True)
        for name,item in zip(keys,stage(keys)):
            x,y,v=item;stem=Path(name).stem
            Image.fromarray(x).save(dataset/'images'/split/(stem+'.png'))
            contours,_=cv2.findContours(y,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            lines=[]
            for c in contours:
                p=c.reshape(-1,2)
                if len(p)<3:continue
                lines.append('0 '+' '.join(f'{q:.7f}' for q in (p.astype(float)/512).ravel()))
            assert lines,name
            (dataset/'labels'/split/(stem+'.txt')).write_text('\n'.join(lines))
    cfg=dataset/'data.yaml';cfg.write_text(yaml.safe_dump({'path':str(dataset),'train':'images/train','val':'images/val','names':{0:'fracture'}}))
    report.update(status='running',train=128,dev=24,epochs=6,batch=2,nominal_updates=384)
    receipt()
    model=YOLO('yolo11n-seg.pt')
    result=model.train(data=str(cfg),epochs=6,imgsz=512,batch=2,nbs=2,device=0,workers=0,seed=42,project=str(TMP/'runs'),name='baseline',optimizer='AdamW',lr0=.0003,warmup_epochs=0,mosaic=0,mixup=0,copy_paste=0,degrees=0,translate=0,scale=0,shear=0,perspective=0,fliplr=.5,flipud=0,hsv_h=0,hsv_s=0,hsv_v=0,plots=False,amp=True,verbose=False,save_period=-1)
    weight=TMP/'runs'/'baseline'/'weights'/'last.pt'
    assert weight.exists()
    model=YOLO(str(weight));ds=[];ps=[];rs=[]
    for name,item in zip(dev_ids,stage(dev_ids)):
        x,y,v=item
        pred=model.predict(source=str(dataset/'images'/'val'/(Path(name).stem+'.png')),imgsz=512,conf=.25,iou=.7,retina_masks=True,device=0,verbose=False)[0]
        a=np.zeros_like(y,dtype=bool)
        if pred.masks is not None:a=(pred.masks.data.detach().cpu().numpy()>0.5).any(axis=0)
        a=a&v.astype(bool);b=y.astype(bool)&v.astype(bool);tp=(a&b).sum()
        ds.append(float(2*tp/max(1,a.sum()+b.sum())));ps.append(float(tp/max(1,a.sum())));rs.append(float(tp/max(1,b.sum())))
    report.update(status='completed',dice=float(np.mean(ds)),precision=float(np.mean(ps)),recall=float(np.mean(rs)),per_image_dice=ds,checkpoint='final epoch, not best mAP',conf=.25)
    receipt();print('YOLO BASELINE',report,flush=True)
except Exception as e:
    report['status']='failed';report['error']=repr(e);receipt();raise
finally:
    # Own temporary training artifacts, model downloads and dependency target only.
    os.chdir(D);shutil.rmtree(TMP,ignore_errors=True)
    for name in ['yolo_helper.json','yolo_helper.tmp']:
        q=D/name
        if q.exists():q.unlink()
