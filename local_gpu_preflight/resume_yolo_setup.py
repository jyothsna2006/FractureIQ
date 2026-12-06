from pathlib import Path
p=Path(__file__).with_name('run_yolo_baseline.py')
s=p.read_text(encoding='utf-8')
s=s.replace("sys.path.insert(0,str(PKG))","sys.path.append(str(PKG))")
start=s.index("    def pip(*args):")
end=s.index("    # Import known local staging",start)
s=s[:start]+'''    sys.path.append(str(PKG))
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
'''+s[end:]
# Parent environment takes precedence over interrupted isolated duplicate numpy installation.
s=s.replace("os.chdir(TMP);os.environ['YOLO_CONFIG_DIR']=str(TMP/'config')","os.chdir(TMP);os.environ['YOLO_CONFIG_DIR']=str(TMP/'config')")
# Avoid writing native checkpoints during each intermediate epoch; final checkpoint still required.
s=s.replace("plots=False,amp=True,verbose=False)","plots=False,amp=True,verbose=False,save_period=-1)")
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('Resume patch compiled; use existing packages, verify CUDA NMS.')
