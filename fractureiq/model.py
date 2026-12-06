import os
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

BACKBONE='nvidia/mit-b0'
REGIONS=['wrist','forearm','elbow']

class FractureModel(nn.Module):
    def __init__(self, pretrained=False, encoder=None, variant="legacy"):
        super().__init__()
        if encoder is None:
            from transformers import SegformerModel, SegformerConfig
            encoder=SegformerModel.from_pretrained(os.environ.get("FRACTUREIQ_BACKBONE", BACKBONE)) if pretrained else SegformerModel(SegformerConfig())
        if variant not in {"legacy","stride16"}: raise ValueError("Unknown model variant")
        self.variant=variant
        self.encoder=encoder
        dims=[32,64,160,256]
        self.cls=nn.Linear(256,1); self.region=nn.Linear(256,3)
        self.proj=nn.ModuleList(nn.Linear(d,128) for d in dims)
        self.seg=nn.Sequential(nn.Conv2d(512,128,1),nn.GroupNorm(8,128),nn.GELU(),nn.Conv2d(128,1,1))
        self.queries=nn.Parameter(torch.randn(16,128)*.02)
        self.memory=nn.Linear(160 if variant=="stride16" else 256,128)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(128,4,256,batch_first=True),2)
        self.box=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,4))
        self.obj=nn.Linear(128,1)
        if variant=="stride16": nn.init.constant_(self.obj.bias,-2.2)
    def forward(self,x):
        hs=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        h=hs[-1]; pooled=h.mean((2,3))
        features=[]
        for f,p in zip(hs,self.proj):
            z=p(f.permute(0,2,3,1)).permute(0,3,1,2)
            features.append(F.interpolate(z,size=hs[0].shape[-2:],mode='bilinear',align_corners=False))
        seg=F.interpolate(self.seg(torch.cat(features,1)),size=x.shape[-2:],mode='bilinear',align_corners=False)[:,0]
        if self.variant=="stride16": h=hs[-2]
        yy,xx=torch.meshgrid(torch.linspace(0,1,h.shape[2],device=h.device),torch.linspace(0,1,h.shape[3],device=h.device),indexing='ij')
        freq=torch.arange(1,33,device=h.device)*torch.pi
        pos=torch.cat([(xx[...,None]*freq).sin(),(xx[...,None]*freq).cos(),(yy[...,None]*freq).sin(),(yy[...,None]*freq).cos()],-1).reshape(1,-1,128)
        mem=self.memory(h.flatten(2).transpose(1,2))+pos
        q=self.decoder(self.queries[None].expand(x.shape[0],-1,-1),mem)
        raw=self.box(q).sigmoid(); lo=torch.minimum(raw[...,:2],raw[...,2:]); hi=torch.maximum(raw[...,:2],raw[...,2:])
        if self.variant=="stride16":
            center,extent=raw.split(2,dim=-1)
            half=extent*torch.minimum(center,1-center)
            lo,hi=center-half,center+half
        return dict(cls=self.cls(pooled)[:,0],region=self.region(pooled),seg=seg,boxes=torch.cat([lo,hi],-1),obj=self.obj(q)[...,0])

def giou(a,b):
    lo=torch.maximum(a[..., :2],b[..., :2]); hi=torch.minimum(a[...,2:],b[...,2:]); inter=(hi-lo).clamp(min=0).prod(-1)
    union=(a[...,2:]-a[...,:2]).clamp(min=0).prod(-1)+(b[...,2:]-b[...,:2]).clamp(min=0).prod(-1)-inter
    enclosing=(torch.maximum(a[...,2:],b[...,2:])-torch.minimum(a[...,:2],b[...,:2])).clamp(min=0).prod(-1)
    return inter/union.clamp(min=1e-7)-(enclosing-union)/enclosing.clamp(min=1e-7)

def losses(out, targets, pos_weight=1.0, balanced_queries=False):
    zero=out['cls'].sum()*0; terms={k:[] for k in ['cls','region','det','seg']}
    for i,t in enumerate(targets):
        if t['label'] is not None: terms['cls'].append(F.binary_cross_entropy_with_logits(out['cls'][i],out['cls'].new_tensor(float(t['label'])), pos_weight=out['cls'].new_tensor(pos_weight)))
        if t['region'] in REGIONS: terms['region'].append(F.cross_entropy(out['region'][i:i+1],torch.tensor([REGIONS.index(t['region'])],device=out['cls'].device)))
        if t['mask'] is not None and t.get('mask_complete', True):
            p=out['seg'][i].float(); y=t['mask'].to(p.device)
            valid = t.get('mask_valid')
            if valid is not None:
                valid = valid.to(p.device)
                p, y = p[valid], y[valid]
            prob=p.sigmoid(); dice=(2*(prob*y).sum()+1)/(prob.sum()+y.sum()+1)
            terms['seg'].append(F.binary_cross_entropy_with_logits(p,y)+1-dice)
        if t['boxes'] is not None and t.get('boxes_complete', True):
            b=out['boxes'][i].float(); o=out['obj'][i].float(); g=torch.as_tensor(t['boxes'],device=b.device,dtype=b.dtype).reshape(-1,4); y=torch.zeros_like(o); loss=zero
            if len(g):
                cost=torch.cdist(b,g,p=1)+1-giou(b[:,None],g[None,:])-o.sigmoid()[:,None]
                r,c=linear_sum_assignment(cost.detach().cpu().numpy()); r=torch.as_tensor(r,device=b.device); c=torch.as_tensor(c,device=b.device); y[r]=1
                loss=5*F.l1_loss(b[r],g[c])+2*(1-giou(b[r],g[c])).mean()
            # only complete annotation rows enter this branch
            if balanced_queries:
                elements=F.binary_cross_entropy_with_logits(o,y,reduction='none')
                objectness=(elements*y).sum()/y.sum().clamp_min(1)
                objectness+=.25*(elements*(1-y)).sum()/(1-y).sum().clamp_min(1)
            else:
                objectness=F.binary_cross_entropy_with_logits(o,y,weight=1+3*y)
            terms['det'].append(loss+objectness)
    vals={k:torch.stack(v).mean() if v else zero for k,v in terms.items()}
    return sum(vals.values()),vals
