"""Frozen V4 inference helpers extracted from the original recipe."""
import random
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
SIZE=1536; EVAL=768; CROP=512

def norm(im,sz):
    im=im.resize((sz,sz),Image.Resampling.BILINEAR)
    a=np.array(im,dtype=np.float32)/255.
    x=torch.from_numpy(a)[None].repeat(3,1,1)
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def overlap(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
    return i/max(u,1e-8)

def region(box,jitter=False):
    x1,y1,x2,y2=box; cx=(x1+x2)/2; cy=(y1+y2)/2
    side=max(.12,min(.75,2.2*max(x2-x1,y2-y1)))
    if jitter:
        side=np.clip(side*random.uniform(.8,1.25),.12,.8); cx+=random.uniform(-.15,.15)*side; cy+=random.uniform(-.15,.15)*side
    n=max(32,min(SIZE,int(round(side*SIZE))))
    a=max(0,min(SIZE-n,round(cx*SIZE-n/2))); b=max(0,min(SIZE-n,round(cy*SIZE-n/2)))
    return int(a),int(b),int(a+n),int(b+n)

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.GELU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.GELU())

def up(x,ref): return F.interpolate(x,size=ref.shape[-2:],mode='bilinear',align_corners=False)

class RoiMask(nn.Module):
    def __init__(self,encoder):
        super().__init__(); self.encoder=encoder
        self.p=nn.ModuleList([nn.Conv2d(c,32,1) for c in [32,64,160,256]])
        self.d16=Block(64,32); self.d8=Block(64,32); self.d4=Block(64,32)
        self.detail=nn.Sequential(nn.Conv2d(3,16,3,stride=2,padding=1),nn.GroupNorm(4,16),nn.GELU())
        self.d2=Block(48,16); self.full=nn.Sequential(nn.Conv2d(19,16,3,padding=1),nn.GELU(),nn.Conv2d(16,1,1))
    def forward(self,x):
        h=self.encoder(pixel_values=x,output_hidden_states=True).hidden_states
        p=[m(f) for m,f in zip(self.p,h)]
        d=self.d16(torch.cat([up(p[3],p[2]),p[2]],1))
        d=self.d8(torch.cat([up(d,p[1]),p[1]],1)); d=self.d4(torch.cat([up(d,p[0]),p[0]],1))
        detail=self.detail(x); d=self.d2(torch.cat([up(d,detail),detail],1))
        return self.full(torch.cat([up(d,x),x],1))[:,0]

def segforward(net,x):
    hs=net.encoder(pixel_values=x,output_hidden_states=True).hidden_states
    fs=[F.interpolate(p(h.permute(0,2,3,1)).permute(0,3,1,2),size=hs[0].shape[-2:],mode='bilinear',align_corners=False) for p,h in zip(net.proj,hs)]
    return F.interpolate(net.seg(torch.cat(fs,1)),size=x.shape[-2:],mode='bilinear',align_corners=False)[:,0]
