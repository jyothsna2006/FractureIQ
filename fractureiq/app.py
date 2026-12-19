"""Offline, loopback-only research application and CLI. No image retention."""
import argparse,base64,binascii,io,json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import BoundedSemaphore
from time import perf_counter
from urllib.parse import urlsplit
from PIL import Image, ImageOps
from .inference import Engine,ROOT,NOTICE,valid_image
from .data import dicom_image
MAX_BODY=36*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000


def demo_content(path, directory):
    manifest = directory/'library.json'
    if path == '/demo-cases':
        return (manifest.read_bytes() if manifest.is_file() else b'[]'), 'application/json; charset=utf-8'
    prefix = '/demo-cases/assets/'
    if not path.startswith(prefix) or not manifest.is_file():
        return None
    name = path.removeprefix(prefix)
    formats = {'.jpg':'image/jpeg', '.jpeg':'image/jpeg', '.png':'image/png'}
    file = directory/name
    if not name or Path(name).name != name or file.suffix.lower() not in formats:
        return None
    library = json.loads(manifest.read_text(encoding='utf-8'))
    assets = {value for case in library for view in case['views']
              for key in ('image','reference_mask','thumbnail') if (value := view.get(key))}
    if name not in assets or file.resolve().parent != directory.resolve() or not file.is_file():
        return None
    return file.read_bytes(), formats[file.suffix.lower()]


def read_source_image(blob, name=''):
    if len(blob)>12*1024*1024:raise ValueError('Maximum image file size is 12 MiB.')
    stream=io.BytesIO(blob)
    if name.lower().endswith(('.dcm','.dicom')):
        return dicom_image(stream)
    try:
        with Image.open(stream) as im:
            if im.format not in ['PNG','JPEG','TIFF','BMP']:raise ValueError('Use PNG, JPEG, TIFF, BMP or DICOM.')
            if min(im.size) < 32 or im.width * im.height > 20_000_000:
                raise ValueError('Image must be at least 32 pixels per side and at most 20 megapixels.')
            return ImageOps.exif_transpose(im)
    except Image.DecompressionBombError as exc:
        raise ValueError('Maximum image size is 20 megapixels.') from exc


def read_image(blob, name=''):
    return valid_image(read_source_image(blob, name))


def png(im):
    b=io.BytesIO();im.save(b,format='PNG');return base64.b64encode(b.getvalue()).decode('ascii')
def serialize(result):
    if 'preprocessed' in result:result['preprocessed_png']=png(Image.fromarray(result.pop('preprocessed')))
    if 'mask' in result:result['mask_png']=png(Image.fromarray(result.pop('mask')*255))
    if 'anatomy_masks' in result:
        result['anatomy_pngs']={k:png(Image.fromarray(v*255)) for k,v in result.pop('anatomy_masks').items()}
    for stage in result.get('pipeline', ()):
        if 'preview' in stage:
            stage['preview_png'] = png(stage.pop('preview'))
    return result
def analyze_request(engine,data):
    def decode(field, *, preserve_depth=False):
        started = perf_counter()
        item=data[field]
        if not isinstance(item,dict) or not isinstance(item.get('base64'),str):
            raise ValueError(f'Invalid {field} image field.')
        view = read_source_image(base64.b64decode(item['base64'],validate=True),str(item.get('name','')))
        if not preserve_depth:
            view = valid_image(view)
        return view, round((perf_counter() - started) * 1000, 2)
    for field in ['segmentation','anatomy','pediatric','confirmed_positive','split_composite','intermediates']:
        if field in data and type(data[field]) is not bool:raise ValueError('Invalid option '+field)
    split=data.get('split_composite',False)
    has_second = data.get('second') is not None
    if split and has_second:
        raise ValueError('Use separate files or a confirmed composite, not both.')
    im, decode_ms = decode('image', preserve_depth=split)
    second, second_decode_ms = decode('second') if has_second else (None, None)
    split_ms = None
    if split:
        started = perf_counter()
        if im.width<64:raise ValueError('Each split view must be at least 32 pixels wide.')
        midpoint=im.width//2
        second=valid_image(im.crop((midpoint,0,im.width,im.height)))
        im=valid_image(im.crop((0,0,midpoint,im.height)))
        split_ms = round((perf_counter() - started) * 1000, 2)
    opts={k:data.get(k,False) for k in ['segmentation','anatomy','pediatric','confirmed_positive']}
    if data.get('intermediates'):
        opts['intermediates'] = True
    def review(view,paired,options,elapsed):
        result=serialize(engine.analyze(view,data['region'],paired,**options))
        result['preview_png']=png(view)
        stages = result.setdefault('pipeline', [])
        prefix = []
        if elapsed is not None:
            detail = 'Decoded at source depth and applied supported orientation metadata.' if split else 'Decoded, oriented and prepared the local image in grayscale.'
            prefix.append({'stage': 'File decoding', 'status': 'completed', 'detail': detail, 'elapsed_ms': elapsed})
        if split_ms is not None:
            prefix.append({'stage': 'Confirmed midpoint split', 'status': 'completed', 'detail': 'Cropped at source depth and prepared each view separately. The right crop keeps any odd final column.', 'elapsed_ms': split_ms} if elapsed is not None else
                          {'stage': 'Shared image decoding and split', 'status': 'shared', 'detail': 'See the left view for the measured time of this shared operation.'})
        stages[:0] = prefix
        return result
    result=review(im,second,opts,decode_ms)
    result['view_label']='Left half' if split else 'Primary view'
    result['source_layout']='explicit_equal_halves' if split else ('separate_files' if second is not None else 'single_view')
    if second is not None:
        secondary=review(second,None,{**opts,'confirmed_positive':False},second_decode_ms)
        secondary['view_label']='Right half' if split else 'Second view';result['second_result']=secondary
    return result
def serve(engine,port):
    analysis_slot = BoundedSemaphore(1)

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
            geometry_scripts = {'/geometry.js': 'geometry.js', '/geometry-lab.js': 'app.js'}
            if path in geometry_scripts:
                return self.send(200, (ROOT/'phase2_demo'/'web'/geometry_scripts[path]).read_bytes(), 'text/javascript; charset=utf-8')
            if path == '/demo-cases' or path.startswith('/demo-cases/'):
                try:
                    asset = demo_content(path, ROOT/'app'/'demo_cases')
                except (OSError, ValueError, KeyError, TypeError):
                    return self.json(500, {'error':'The local demo library could not be read.'})
                if asset is None:
                    return self.json(404, {'error':'Demo asset not found.'})
                return self.send(200, *asset)
            static={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),'/styles.css':('styles.css','text/css; charset=utf-8'),'/favicon.png':('favicon.png','image/png')}
            if path not in static:return self.json(404,{'error':'Not found'})
            file,typ=static[path];self.send(200,(ROOT/'app'/file).read_bytes(),typ)
        def do_POST(self):
            if not self.allowed():return self.json(403,{'error':'Local access only'})
            if self.path!='/analyze':return self.json(404,{'error':'Not found'})
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.json(415,{'error':'JSON required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
            except ValueError:
                return self.json(400,{'error':'Invalid request size.'})
            if not 0<n<=MAX_BODY:return self.json(413,{'error':'Invalid request size or body exceeds 36 MiB.'})
            if not analysis_slot.acquire(blocking=False):
                return self.json(503,{'error':'Another analysis is running. Retry when it finishes.'})
            try:
                self.connection.settimeout(180)
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError('Expected JSON object')
                return self.json(200,analyze_request(engine,data))
            except (ValueError,KeyError,TypeError,binascii.Error,OSError,RuntimeError,ImportError) as e:return self.json(400,{'error':str(e)})
            except Exception:return self.json(500,{'error':'Inference failed. Review the local environment; no result was produced.'})
            finally:
                analysis_slot.release()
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
