from pathlib import Path
p=Path(__file__).with_name('compare_frozen_segmentation.py')
s=p.read_text(encoding='utf-8')
old="        x,y,v=rn['letterbox'](im,mask)\n        with torch.autocast('cuda',dtype=torch.float16):p,_=m(x[None].cuda())"
new="""        if vref is None:x,y,v=rn['letterbox'](im,mask)
        else:
            # Test inference geometry uses image dimensions only, including subpixel fractures.
            w,h=im.size;scale=min(512/w,512/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));a,b=(512-nw)//2,(512-nh)//2
            xx=Image.new('L',(512,512));xx.paste(im.resize((nw,nh),Image.Resampling.LANCZOS),(a,b))
            x=torch.from_numpy(np.array(xx,dtype=np.float32)/255).repeat(3,1,1)
            x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            v=torch.zeros(512,512);v[b:b+nh,a:a+nw]=1
        with torch.autocast('cuda',dtype=torch.float16):p,_=m(x[None].cuda())"""
assert old in s
s=s.replace(old,new).replace("p=predict_reduced(im,native_mask(im,name),v)","p=predict_reduced(im,None,v)")
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('Comparison script verified; test reduced-model input uses image geometry only')
