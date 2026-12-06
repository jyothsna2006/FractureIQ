import pathlib,ast,json,re,collections,hashlib,time
p=pathlib.Path(__file__).parent
s=p/'audit_expansion.py'
t=s.read_text(encoding='utf-8').replace("sum(x[1]>=.9 for x in v)","int(sum(x[1]>=.9 for x in v))")
t=t.replace("ap=D/'xray_frac_dateset.zip'\nif ap.exists()", "ap=D/'zenodo_verified.zip' if (D/'zenodo_verified.zip').exists() else D/'xray_frac_dateset.zip'\nif ap.exists()")
t=t.replace("(D/'audit_report.json').write_text(json.dumps(out,indent=2))","(D/'audit_report.tmp').write_text(json.dumps(out,indent=2));(D/'audit_report.tmp').replace(D/'audit_report.json')")
s.write_text(t,encoding='utf-8')
raw=(p/'audit_expansion.log').read_bytes()
log=raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8',errors='replace')
line=next(l for l in log.splitlines() if l.startswith('bone-fracture-detection-computer-vision-project.zip '))
source=ast.literal_eval(re.sub(r'np\.int64\((\d+)\)',r'\1',line.split(' ',1)[1]))
rows=[json.loads(x) for x in (p/'weak_train_candidates.jsonl').read_text().splitlines()]
assert len(rows)==196 and all(x['split']=='train' for x in rows)
report={'scope':'initial source audit recovered from completed console output and written candidate manifest; excludes unfinished Zenodo archive','sources':{'bone-fracture-detection-computer-vision-project.zip':source},'candidate_total':len(rows),'candidate_train_counts':dict(collections.Counter(r['region'] for r in rows)),'protected_hash_only_images':{'FracAtlas':4026,'OrthoFrac-XR':1493,'MFXR':4578},'candidate_manifest_sha256':hashlib.sha256((p/'weak_train_candidates.jsonl').read_bytes()).hexdigest(),'zenodo_status':'pending checksum-verified archive','limitations':['patient identity and cross-source GRAZ screening unavailable; weak labels only','exact exclusion breakdown not recovered; full corrected audit will regenerate it']}
(p/'audit_report.tmp').write_text(json.dumps(report,indent=2));(p/'audit_report.tmp').replace(p/'audit_report.json')
print('Recovered and fixed',report['candidate_train_counts'],flush=True)
