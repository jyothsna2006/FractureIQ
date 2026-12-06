"""Offline, loopback-only research application and CLI. No image retention."""
import argparse,base64,binascii,io,json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from PIL import Image
import numpy as np
from .inference import Engine,ROOT,NOTICE,valid_image
from .data import dicom_image
MAX_BODY=36*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000
def read_image(blob,name=''):
    if len(blob)>12*1024*1024:raise ValueError('Maximum image file size is 12 MiB.')
    stream=io.BytesIO(blob)
    if name.lower().endswith(('.dcm','.dicom')):return valid_image(dicom_image(stream))
    with Image.open(stream) as im:
        if im.format not in ['PNG','JPEG','TIFF','BMP']:raise ValueError('Use PNG, JPEG, TIFF, BMP or DICOM.')
        return valid_image(im)
def png(im):
    b=io.BytesIO();im.save(b,format='PNG');return base64.b64encode(b.getvalue()).decode('ascii')
def serialize(result):
    if 'mask' in result:result['mask_png']=png(Image.fromarray(result.pop('mask')*255))
    if 'anatomy_masks' in result:
        result['anatomy_pngs']={k:png(Image.fromarray(v*255)) for k,v in result.pop('anatomy_masks').items()}
    return result
def analyze_request(engine,data):
    def decode(field):
        item=data[field]
        if not isinstance(item,dict):raise ValueError('Invalid image field.')
        return read_image(base64.b64decode(item['base64'],validate=True),str(item.get('name','')))
    for field in ['segmentation','anatomy','pediatric','confirmed_positive']:
        if field in data and type(data[field]) is not bool:raise ValueError('Invalid option '+field)
    im=decode('image');second=decode('second') if data.get('second') else None
    result=engine.analyze(im,data['region'],second,**{k:data.get(k,False) for k in ['segmentation','anatomy','pediatric','confirmed_positive']})
    result=serialize(result)
    result['preview_png']=png(im)
    return result
def serve(engine,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass # Avoid logging medical request details.
        def send(self,status,payload,typ='application/json; charset=utf-8'):
            self.send_response(status);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob: data:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(payload)
        def json(self,status,obj):self.send(status,json.dumps(obj,allow_nan=False).encode())
        def allowed(self):
            # Reject cross-site requests and DNS rebinding; no external interface.
            return self.headers.get('Host') in [f'127.0.0.1:{port}',f'localhost:{port}'] and self.headers.get('Origin') in [None,f'http://127.0.0.1:{port}',f'http://localhost:{port}']
        def do_GET(self):
            if not self.allowed():return self.json(403,{'error':'Local access only'})
            path=urlsplit(self.path).path
            if path=='/health':return self.json(200,{'status':'ready','device':str(engine.device),'clinical_release':False,'models':len(engine.spec['models'])})
            static={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/styles.css':('styles.css','text/css; charset=utf-8')}
            if path not in static:return self.json(404,{'error':'Not found'})
            file,typ=static[path];self.send(200,(ROOT/'app'/file).read_bytes(),typ)
        def do_POST(self):
            if not self.allowed():return self.json(403,{'error':'Local access only'})
            if self.path!='/analyze':return self.json(404,{'error':'Not found'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.json(415,{'error':'JSON required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=MAX_BODY:return self.json(413,{'error':'Request too large'})
                self.connection.settimeout(180)
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError('Expected JSON object')
                return self.json(200,analyze_request(engine,data))
            except (ValueError,KeyError,TypeError,binascii.Error,OSError,RuntimeError,ImportError) as e:return self.json(400,{'error':str(e)})
            except Exception:return self.json(500,{'error':'Inference failed. Review the local environment; no result was produced.'})
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'FractureIQ research workspace: http://127.0.0.1:{port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();engine.clear()
def main():
    p=argparse.ArgumentParser(description=NOTICE)
    p.add_argument('--device',choices=['cpu','cuda'])
    sub=p.add_subparsers(dest='cmd',required=True)
    web=sub.add_parser('serve');web.add_argument('--port',type=int,default=8765)
    cli=sub.add_parser('analyze');cli.add_argument('image',type=Path);cli.add_argument('--region',required=True,choices=['wrist','forearm','elbow']);cli.add_argument('--second',type=Path);cli.add_argument('--segmentation',action='store_true');cli.add_argument('--anatomy',action='store_true');cli.add_argument('--pediatric',action='store_true');cli.add_argument('--confirmed-positive',action='store_true');cli.add_argument('--output',type=Path)
    a=p.parse_args();engine=Engine(device=a.device)
    if a.cmd=='serve':serve(engine,a.port)
    else:
        im=read_image(a.image.read_bytes(),a.image.name);second=read_image(a.second.read_bytes(),a.second.name) if a.second else None
        result=serialize(engine.analyze(im,a.region,second,a.segmentation,a.anatomy,a.pediatric,a.confirmed_positive))
        content=json.dumps(result,indent=2,allow_nan=False)
        if a.output:a.output.write_text(content,encoding='utf-8')
        else:print(content)
if __name__=='__main__':main()
