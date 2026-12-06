"""Development-only test of box-prompt masks and auxiliary weak localization training."""
from pathlib import Path
import ast,json,time,shutil
p=Path(__file__).with_name('run_root_cause_gpu.py')
s=p.read_text(encoding='utf-8')
exec(compile(s[:s.rindex('\ntry:\n    native=native_images')].replace('\nsave()\ndef seed(v):','\ndef seed(v):',1),str(p),'exec'))
from PIL import ImageDraw
from transformers import SamModel,SamProcessor
from huggingface_hub import HfApi
D=PROJECT/'segmentation_data_expansion'
report={'status':'running','scope':'local selection only; no final test or reserve accessed for model evaluation; no certified wrist replacement','trials':{},'errors':{}}
def save():
    q=D/'expansion_preflight.tmp';q.write_text(json.dumps(report,indent=2));q.replace(D/'expansion_preflight.json')
save()
ids=old['segmentation_split'];dev=ids['inner_dev'];trids=ids['train']
def masks():
    repo='wanglab/medsam-vit-base';rev='1ed1aa5569848b9bb9e4f06b0ce83caca168ddde'
    cache=D/'temporary_medsam_cache'
    try:
        proc=SamProcessor.from_pretrained(repo,revision=rev,cache_dir=str(cache),trust_remote_code=False)
        model=SamModel.from_pretrained(repo,revision=rev,cache_dir=str(cache),trust_remote_code=False,torch_dtype=torch.float16).cuda().eval()
        hist=[]
        for name,im,m in native_images(dev):
            target=np.asarray(m)>0;box=m.getbbox();x1,y1,x2,y2=box
            with torch.inference_mode():
                data=proc(images=im.convert('RGB'),input_boxes=[[list(box)]],return_tensors='pt')
                feed={k:(v.cuda().half() if k=='pixel_values' else v.cuda()) for k,v in data.items() if k in ('pixel_values','input_boxes')}
                out=model(**feed,multimask_output=False)
                raw=proc.image_processor.post_process_masks(out.pred_masks.float().cpu(),data['original_sizes'],data['reshaped_input_sizes'],binarize=False)[0].squeeze()
                pred=raw.numpy()>0
            bb=np.zeros_like(target);bb[y1:y2,x1:x2]=True
            dice2=lambda a,b:float(2*(a&b).sum()/max(1,a.sum()+b.sum()))
            hist.append({'id':name,'medsam_dice':dice2(pred,target),'box_dice':dice2(bb,target),'predicted_fraction':float(pred.mean()),'prompt_iou':float(out.iou_scores.float().mean())})
            report['medsam']={'repo':repo,'revision':rev,'oracle_box_only':True,'images':hist,'mean_dice':float(np.mean([r['medsam_dice'] for r in hist])),'mean_box_dice':float(np.mean([r['box_dice'] for r in hist]))};save()
            print('MEDSAM',hist[-1],flush=True)
        m=report['medsam'];m['pass']=m['mean_dice']>=.55 and m['mean_dice']>=m['mean_box_dice']+.05
        del model;gc.collect();torch.cuda.empty_cache();save()
    finally:
        if cache.exists():shutil.rmtree(cache,ignore_errors=True)
def pilot():
    # Audit is independently running; fail closed if receipt or candidate manifest missing.
    for _ in range(60):
        if (D/'audit_report.json').exists() and (D/'weak_train_candidates.jsonl').exists():break
        time.sleep(5)
    ar=json.loads((D/'audit_report.json').read_text())
    rows=[json.loads(x) for x in (D/'weak_train_candidates.jsonl').read_text().splitlines() if x.strip()]
    # No external wrist labels until GRAZPEDWRI identity/near-duplicate comparison is possible.
    candidates=[r for r in rows if r['region'] in ('forearm','elbow')]
    candidates=sorted(candidates,key=lambda r:hashlib.sha256((r['source']+r['member']).encode()).hexdigest())[:128]
    assert len(candidates)>=32,('insufficient screened auxiliary images',len(candidates))
    # Coarse masks are ONLY box-derived localization supervision, never reference masks.
    weak=[]
    for r in candidates:
        with zipfile.ZipFile(D/r['source']) as z:
            im=Image.open(io.BytesIO(z.read(r['member']))).convert('L')
            w,h=im.size;mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask)
            for q in r['polygons']:
                xs=q[::2];ys=q[1::2];draw.rectangle((min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h),fill=255)
            weak.append(letterbox(im,mask))
    clean=[letterbox(im,m) for _,im,m in native_images(trids)]
    va=[letterbox(im,m) for _,im,m in native_images(dev)]
    report['cohort']={'weak':len(weak),'by_region':{r:sum(x['region']==r for x in candidates) for r in ['elbow','forearm']},'clean':len(clean),'dev':len(va),'weak_source_ids':[r['member'] for r in candidates],'no_wrist_weak_labels':True};save()
    def train(name,sd,aux):
        seed(sd);rng=random.Random(sd);net=Net().cuda();sc=torch.amp.GradScaler('cuda')
        opt=torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':2e-5},{'params':[p for k,p in net.named_parameters() if not k.startswith('encoder.')],'lr':3e-4}],weight_decay=.01)
        hist=[]
        for step in range(1,385):
            ds=weak if aux and step<=128 else clean
            x,y,v=batch_data(ds,rng.sample(range(len(ds)),2));net.train()
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1);v=v.flip(-1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p,l=net(x)
                if aux and step<=128:
                    # Box-localization supervision on the dense auxiliary branch only.
                    t=F.adaptive_max_pool2d(y[:,None],l.shape[-2:])[:,0]
                    valid=F.adaptive_avg_pool2d(v[:,None],l.shape[-2:])[:,0]>.5
                    bce=F.binary_cross_entropy_with_logits(l.float(),t,reduction='none')
                    pos=t*valid;neg=(1-t)*valid
                    loss=.5*(bce*pos).sum()/pos.sum().clamp_min(1)+.5*(bce*neg).sum()/neg.sum().clamp_min(1)
                else:loss=objective(p,y,v,l,'old')
            assert torch.isfinite(loss)
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);sc.step(opt);sc.update()
            if step in [128,192,256,320,384]:
                rec=evaluate(net,va);rec['step']=step;hist.append(rec)
                report['trials'][name]={'seed':sd,'auxiliary_box_steps':128 if aux else 0,'history':hist,'best_after_finetune':max((r for r in hist if r['step']>128),key=lambda r:r['dice'],default=None)};save()
                print(name,step,rec['dice'],flush=True)
        del net,opt,sc;gc.collect();torch.cuda.empty_cache()
    train('reference_42',42,False);train('weak_aux_42',42,True)
    def compare(sd):
        a=report['trials']['reference_'+str(sd)]['best_after_finetune']['dice'];b=report['trials']['weak_aux_'+str(sd)]['best_after_finetune']['dice']
        return {'reference':a,'candidate':b,'gain':b-a,'passed':b>=.45 and b-a>=.05}
    report['selection']=compare(42);save()
    if report['selection']['passed']:
        train('reference_73',73,False);train('weak_aux_73',73,True);report['repeat']=compare(73);save()
try:
    try:masks()
    except Exception as e:report['errors']['medsam']=repr(e);save();print('MEDSAM FAILED',repr(e),flush=True);gc.collect();torch.cuda.empty_cache()
    try:pilot()
    except Exception as e:report['errors']['pilot']=repr(e);save();print('PILOT FAILED',repr(e),flush=True)
    report['status']='completed_with_errors' if report['errors'] else 'completed'
    report['decision']='reserve confirmation and full overlap screening required before Kaggle' if report.get('repeat',{}).get('passed') else 'no Kaggle submission until a candidate passes'
    save()
finally:gc.collect();torch.cuda.empty_cache()
