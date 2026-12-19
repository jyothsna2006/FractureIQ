"""Independent loopback server with an optional authorized local case manifest."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse,json,re,threading,time
from demo_runner import payload,http_json
WEB=Path(__file__).resolve().parent/'web'
STATIC={'/':('index.html','text/html; charset=utf-8'),'/index.html':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/geometry.js':('geometry.js','text/javascript; charset=utf-8'),'/styles.css':('styles.css','text/css; charset=utf-8'),'/favicon.svg':('favicon.svg','image/svg+xml'),'/demo.html':('demo.html','text/html; charset=utf-8'),'/demo.js':('demo.js','text/javascript; charset=utf-8')}
def read_cases(manifest):
    if manifest is None:return {},Path.cwd()
    p=Path(manifest).resolve();cases=json.loads(p.read_text(encoding='utf-8'))['cases']
    if not isinstance(cases,list):raise ValueError('Cases must be a list')
    mapped={}
    for c in cases:
        i=c.get('id','')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',i) or i in mapped:raise ValueError('Invalid or duplicate case ID')
        # Validate every permitted file and scope before exposing a case.
        payload(c,p.parent);mapped[i]=c
    return mapped,p.parent
def serve(port,manifest=None,ai_port=8765):
    cases,root=read_cases(manifest);lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):
            return self.headers.get('Host') in (f'127.0.0.1:{port}',f'localhost:{port}') and self.headers.get('Origin') in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}')
        def respond(self,status,data,ctype):
            self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'");self.end_headers();self.wfile.write(data)
        def json(self,status,obj):self.respond(status,json.dumps(obj,allow_nan=False).encode(),'application/json; charset=utf-8')
        def do_GET(self):
            if not self.allowed():return self.json(403,{'error':'Local access only'})
            if self.path=='/api/cases':return self.json(200,{'cases':[{k:c[k] for k in ('id','region','reference_label','source')} for c in cases.values()]})
            if self.path not in STATIC:return self.json(404,{'error':'Not found'})
            file,ctype=STATIC[self.path];self.respond(200,(WEB/file).read_bytes(),ctype)
        def do_POST(self):
            if not self.allowed():return self.json(403,{'error':'Local access only'})
            if self.path!='/api/run':return self.json(404,{'error':'Not found'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.json(415,{'error':'JSON required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024:return self.json(413,{'error':'Invalid request size'})
                self.connection.settimeout(5);j=json.loads(self.rfile.read(n))
                if not isinstance(j,dict) or set(j)!={'id'} or not isinstance(j['id'],str) or j['id'] not in cases:return self.json(400,{'error':'Unknown case'})
            except (ValueError,OSError):return self.json(400,{'error':'Invalid request'})
            if not lock.acquire(blocking=False):return self.json(429,{'error':'Another demo inference is running'})
            try:
                self.connection.settimeout(250)
                p,_=payload(cases[j['id']],root)
                health=http_json('/health',port=ai_port)
                if health.get('clinical_release') is not False:raise ValueError('Research-only backend required')
                t=time.perf_counter();r=http_json('/analyze',p,ai_port)
                if not isinstance(r,dict) or 'findings' not in r:raise ValueError('No findings returned')
                return self.json(200,{'result':r,'elapsed_ms':(time.perf_counter()-t)*1000})
            except (ValueError,OSError):return self.json(502,{'error':'Local inference failed; inspect the FractureIQ backend.'})
            finally:lock.release()
        def log_message(self,*args):pass
    with ThreadingHTTPServer(('127.0.0.1',port),Handler) as server:
        print(f'Geometry lab: http://127.0.0.1:{port} · {len(cases)} configured demo cases',flush=True);server.serve_forever()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766);p.add_argument('--manifest');p.add_argument('--ai-port',type=int,default=8765);a=p.parse_args();serve(a.port,a.manifest,a.ai_port)
