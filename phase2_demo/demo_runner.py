"""Run actual existing FractureIQ HTTP inference on an explicit local case manifest.
No synthetic fallback, no automatic diagnosis, no external requests.
"""
import argparse,base64,hashlib,json,time,re,urllib.request,urllib.error
from pathlib import Path
MAX=12*1024*1024
def image(path):
    p=Path(path)
    if not p.is_file():raise ValueError(f'Image not found: {p}')
    if p.stat().st_size>MAX:raise ValueError('File exceeds 12 MiB')
    b=p.read_bytes()
    return {'name':p.name,'base64':base64.b64encode(b).decode()},hashlib.sha256(b).hexdigest()
def payload(case,root):
    if not isinstance(case,dict) or not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',case.get('id','')):raise ValueError('Invalid case ID')
    if case.get('region') not in ('wrist','forearm','elbow'):raise ValueError('Invalid region')
    if not case.get('source') or not case.get('reference_label') or not case.get('permission_confirmed') is True:raise ValueError('Source, reference label and permission confirmation required')
    for k in ('pediatric','segmentation','anatomy','confirmed_positive','split_composite'):
        if k in case and type(case[k]) is not bool:raise ValueError('Invalid option '+k)
    if case.get('pediatric') and (case['region']!='wrist' or case.get('pediatric_verified') is not True):raise ValueError('Pediatric eligibility requires verified pediatric wrist case')
    if case.get('confirmed_positive') and (case['region']!='forearm' or not case.get('second') or case.get('paired_order_verified') is not True):raise ValueError('Confirmed-positive paired protocol requires verified ordered forearm views')
    if case.get('split_composite') and case.get('second'):raise ValueError('Conflicting image layout')
    if case.get('split_composite') and case.get('midpoint_verified') is not True:raise ValueError('Composite split requires midpoint verification')
    p={'region':case['region'],**{k:case.get(k,False) for k in ('pediatric','segmentation','anatomy','confirmed_positive','split_composite')}}
    p['image'],sha=image(root/case['image']);hashes={'primary':sha}
    if case.get('second'):p['second'],hashes['second']=image(root/case['second'])
    return p,hashes
def http_json(path,body=None,port=8765):
    if not isinstance(port,int) or not 1<=port<=65535:raise ValueError('Invalid port')
    req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'} if body is not None else {})
    # Disable proxies and redirects: the local service is the only target.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(req,timeout=240) as r:
        raw=r.read(100*1024*1024+1)
        if len(raw)>100*1024*1024:raise ValueError('Response exceeds 100 MiB')
        return json.loads(raw)
def run(manifest,out,port):
    manifest=Path(manifest);out=Path(out)
    cases=json.loads(manifest.read_text(encoding='utf-8'))['cases']
    if not isinstance(cases,list) or not cases:raise ValueError('Provide at least one real permitted evaluation case')
    prepared=[];ids=set()
    for c in cases:
        p,h=payload(c,manifest.parent)
        if c['id'] in ids:raise ValueError('Duplicate case ID')
        ids.add(c['id']);prepared.append((c,p,h))
    health=http_json('/health',port=port)
    if health.get('clinical_release') is not False:raise ValueError('Expected research-only FractureIQ health response')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for c,p,h in prepared:
        t=time.perf_counter()
        entry={'id':c['id'],'region':c['region'],'reference_label':c['reference_label'],'source':c['source'],'sha256':h,'options':{k:v for k,v in p.items() if k not in ('image','second')}}
        try:
            result=http_json('/analyze',p,port)
            if not isinstance(result,dict) or 'findings' not in result:raise ValueError('No actual findings returned')
            (out/(c['id']+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
            entry.update({'status':'executed','findings':result['findings'],'detector_status':result.get('detector_status','not_reported'),'detection_candidate_count':len(result.get('boxes',[])) if result.get('detector_status')=='executed' else None,'has_second_result':'second_result' in result})
        except (ValueError,OSError,urllib.error.HTTPError) as e:entry.update(status='failed',error=str(e))
        entry['elapsed_ms']=round((time.perf_counter()-t)*1000,2);rows.append(entry)
        print(c['id'],entry['status'],entry['elapsed_ms'],flush=True)
    summary={'health':health,'cases':rows,'note':'Selected demonstration cases; not performance or clinical validation. Raw output may contain medical images; keep private.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    return 0 if all(r['status']=='executed' for r in rows) else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');p.add_argument('--port',type=int,default=8765);a=p.parse_args();raise SystemExit(run(a.manifest,a.output,a.port))
