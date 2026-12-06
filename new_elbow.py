import json,pathlib
root=pathlib.Path(__file__).parent
src=root/'kaggle_elbow_dev'
dst=root/'kaggle_elbow_dev_v2'; dst.mkdir(exist_ok=True)
n=json.loads((src/'elbow.ipynb').read_text(encoding='utf-8'))
s=''.join(n['cells'][3]['source'])
s=s.replace("classes=set(); excluded=Counter()","classes=set(); class_counts=Counter(); excluded=Counter()")
s=s.replace("c,x,y,w,h=map(float,line.split()); classes.add(c)","c,x,y,w,h=map(float,line.split()); classes.add(c); class_counts[int(c)]+=1\n                if c not in {0.,1.,2.,3.}: raise ValueError('unexpected annotation ID')")
s=s.replace("assert len(classes)==1, f'Unexpected annotation classes {classes}'","assert classes=={0.,1.,2.,3.}, f'Unexpected annotation classes {classes}'\nprint('Verified four publisher annotation IDs; class-agnostic fracture-region localization only',dict(class_counts),flush=True)")
s=s.replace("'classes':sorted(classes)","'classes':sorted(classes),'annotation_id_counts':dict(class_counts),'class_policy':'all publisher annotated fracture-region boxes merged; no semantic subtype interpretation'")
n['cells'][3]['source']=s.splitlines(keepends=True)
n['cells'][0]['source']=['FractureIQ class-agnostic elbow localization development. Publisher annotation IDs 0-3 (zero/one/two/three) are merged based on the published fracture-region annotation protocol. No subtype or binary diagnosis claim. Patient separation unverified.']
for i,c in enumerate(n['cells']):
    if c['cell_type']=='code': compile(''.join(c['source']),str(i),'exec')
(dst/'elbow.ipynb').write_text(json.dumps(n,indent=1),encoding='utf-8')
m=json.loads((src/'kernel-metadata.json').read_text())
m.update(id='sampathk150/fractureiq-elbow-transfer-dev-v2',title='FractureIQ Elbow Transfer Dev V2')
(dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
print('New notebook compiled; four-class schema explicitly checked.')
