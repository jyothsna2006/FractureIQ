from pathlib import Path
p=Path(__file__).with_name('run_preflight.py')
s=p.read_text(encoding='utf-8')
start=s.index('class Cls(nn.Module):')
end=s.index('\ntry:\n    seg();elbow();',start)
new=r'''class Cls(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.head=nn.Linear(256,1) if mode=='A' else nn.Sequential(nn.LayerNorm(256 if mode=='B' else 512),nn.Linear(256 if mode=='B' else 512,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
    def forward(self,h,roi=None):
        a=h[-1].mean((2,3))
        if self.mode=='C': a=torch.cat([a,roi],1)
        return self.head(a)[:,0]
def elbow():
    folder=PROJECT/'regional_data_audit/ortho_cohort'
    rows=[json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()];rows=[r for r in rows if r['split']=='train' and r['group']=='elbow']
    g=defaultdict(list)
    for r in rows:g[r['duplicate_group']].append(r)
    tr=[];va=[];counts=[0,0];vc=[0,0]
    for k,items in sorted(g.items(),key=lambda q:hashlib.sha256(str(q[0]).encode()).hexdigest()):
        cc=[sum(r['label']==l for r in items) for l in [0,1]]
        if all(counts[l]+cc[l]<=32 for l in [0,1]) and len(tr)<64:
            tr+=items;counts=[counts[l]+cc[l] for l in [0,1]]
        elif all(vc[l]+cc[l]<=12 for l in [0,1]) and len(va)<24:
            va+=items;vc=[vc[l]+cc[l] for l in [0,1]]
    assert counts==[32,32] and vc==[12,12],(counts,vc)
    report['elbow_split']={'train':[r['source_id'] for r in tr],'inner_dev':[r['source_id'] for r in va]}
    base=FractureModel(pretrained=False);base.load_state_dict(wrist['model']);base.cuda().eval()
    train=extract(base,tr,folder,False);valid=extract(base,va,folder,False)
    # Actual trained elbow detector, not a max-pooling proxy. Top predicted region only, no oracle.
    elbow_ck=loadzip('elbow-development-checkpoints.zip','best.pt')
    det=FractureModel(pretrained=False);det.load_state_dict(elbow_ck['model']);det.cuda().eval()
    roi_cache={}
    with torch.no_grad():
        for item in train+valid:
            x=item[0][None].cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                o=det(x)
                bb=o['boxes'][0,int(o['obj'][0].argmax())].float().cpu().tolist()
                x1,y1,x2,y2=bb;cx=(x1+x2)/2;cy=(y1+y2)/2;s=max(.18,min(1.,2*max(x2-x1,y2-y1)))
                n=max(16,min(SIZE,round(s*SIZE)));a=max(0,min(SIZE-n,round(cx*SIZE-n/2)));b=max(0,min(SIZE-n,round(cy*SIZE-n/2)))
                crop=F.interpolate(x[:,:,b:b+n,a:a+n],size=(SIZE,SIZE),mode='bilinear',align_corners=False)
                roi=base.encoder(pixel_values=crop).last_hidden_state.mean((2,3))[0].float().cpu()
            roi_cache[id(item)]=roi
    del det;torch.cuda.empty_cache()
    def getroi(items,q):
        return torch.stack([roi_cache[id(items[i])] for i in q]).cuda()
    for name,mode in [('elbow_V3-A_frozen_linear','A'),('elbow_V3-B_balanced_laststage','B'),('elbow_V3-C_detector_roi','C')]:
        torch.manual_seed(42);model=Cls(mode).cuda()
        if mode=='A':model.head.load_state_dict(base.cls.state_dict())
        # B fine-tunes the last transformer stage, not the entire encoder on a 4GB GPU.
        enc=None
        if mode=='B':
            import copy
            enc=copy.deepcopy(base.encoder).cuda()
            for p in enc.parameters():p.requires_grad_(False)
            for p in enc.encoder.block[-1].parameters():p.requires_grad_(True)
            for p in enc.encoder.layer_norm[-1].parameters():p.requires_grad_(True)
        params=[{'params':model.parameters(),'lr':3e-4}]
        if enc is not None:params.append({'params':[p for p in enc.parameters() if p.requires_grad],'lr':2e-5})
        opt=torch.optim.AdamW(params);hist=[];sc=torch.amp.GradScaler('cuda')
        def predict(items,q):
            x,h,y=batch(items,q,False)
            if enc is not None:h=enc(pixel_values=x,output_hidden_states=True).hidden_states
            return model(h,getroi(items,q) if mode=='C' else None),y
        def evaluate():
            model.eval()
            if enc is not None:enc.eval()
            yy=[];pp=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                for q in groups(len(valid)):
                    p,y=predict(valid,q);pp+=p.float().sigmoid().cpu().tolist();yy+=y.cpu().tolist()
            tn,fp,fn,tp=confusion_matrix(yy,np.asarray(pp)>=.5,labels=[0,1]).ravel()
            return dict(auroc=float(roc_auc_score(yy,pp)),accuracy=float((tn+tp)/len(yy)),sensitivity=float(tp/(tp+fn)),specificity=float(tn/(tn+fp)))
        for e in range(4):
            model.train()
            if enc is not None:enc.train()
            for q in groups(len(train),bs=2,shuffle=True,seed=100+e):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    p,y=predict(train,q);loss=F.binary_cross_entropy_with_logits(p,y)
                assert torch.isfinite(loss)
                sc.scale(loss).backward();sc.step(opt);sc.update()
            rec=evaluate();rec['epoch']=e+1;hist.append(rec);print(name,rec,flush=True)
        report['elbow'][name]={'history':hist,'best':max(hist,key=lambda z:z['auroc'])};save();del model,opt,sc,enc;gc.collect();torch.cuda.empty_cache()
    del base,train,valid;gc.collect();torch.cuda.empty_cache()
'''
p.write_text(s[:start]+new+s[end:],encoding='utf-8')
compile(p.read_text(encoding='utf-8'),str(p),'exec')
print('Actual ROI and last-stage fine-tuning variants compiled')
