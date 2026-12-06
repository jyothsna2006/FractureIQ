from pathlib import Path
p=Path(__file__).parent/'audit_expansion.py'
s=p.read_text(encoding='utf-8')
s=s.replace('records=[]','records=[]\nall_eval_stems=set()')
s=s.replace("if not n.startswith(prefix) or '/images/' not in n or not n.lower().endswith(('.jpg','.jpeg','.png')):continue\n            split=n.split('/images/')[0].rsplit('/',1)[-1]; counts['images']+=1;counts['split_'+split]+=1\n            label=n.rsplit('.',1)[0].replace('/images/','/labels/')+'.txt'", """if not n.startswith(prefix) or not n.lower().endswith(('.jpg','.jpeg','.png')):continue
            rel=n[len(prefix):]
            parts=rel.split('/')
            if len(parts)!=3:continue
            if parts[0]=='images':
                split=parts[1];label=prefix+'labels/'+split+'/'+parts[2].rsplit('.',1)[0]+'.txt'
            elif parts[1]=='images':
                split=parts[0];label=prefix+split+'/labels/'+parts[2].rsplit('.',1)[0]+'.txt'
            else:continue
            counts['images']+=1;counts['split_'+split]+=1
            if split!='train':
                all_eval_stems.add(parts[-1].split('.rf.')[0].lower())
                try:
                    with Image.open(io.BytesIO(z.read(n))) as im: eh,ef,_=hashes(im)
                    add(eh);add(ef)
                except Exception:counts['eval_decode_failure']+=1""")
s=s.replace("protected_stems={r['stem'] for r in records if r['split']!='train'}","protected_stems=all_eval_stems|{r['stem'] for r in records if r['split']!='train'}")
s=s.replace("audit(ap,y[:-len('data.yaml')],mapping)","audit(ap,y[:-len('data.yaml')],mapping)\n            assert out['sources'][ap.name]['counts'].get('images')==3715, 'unexpected Zenodo image count'")
assert "parts[0]=='images'" in s and 'all_eval_stems=set()' in s
compile(s,str(p),'exec')
p.write_text(s,encoding='utf-8')
print('Corrected root-level images/train layout and excluded all evaluation filenames and hashes, including empty annotations.')
