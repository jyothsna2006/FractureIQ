"""Frozen regional classification heads."""
import torch
from torch import nn

class Classifier(nn.Module):
    def __init__(self,base): super().__init__(); self.encoder=base.encoder; self.head=base.cls
    def forward(self,x): return self.head(self.encoder(pixel_values=x).last_hidden_state.mean((2,3)))[:,0]

class Subtype(nn.Module):
    def __init__(self,enc):
        super().__init__(); self.encoder=enc; self.head=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,3))
    def forward(self,x):
        b,v,c,h,w=x.shape
        f=self.encoder(pixel_values=x.reshape(b*v,c,h,w)).last_hidden_state.mean((2,3)).reshape(b,v,256)
        return self.head(f.flatten(1))
