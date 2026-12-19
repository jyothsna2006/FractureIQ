import sys,unittest,tempfile,threading,json,urllib.request,urllib.error,socket
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import subprocess,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo_runner import payload,run
ROOT=Path(__file__).resolve().parents[1]
class DemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'test.png').write_bytes(b'test-double bytes, not a radiograph')
        self.case={'id':'fixture','image':'test.png','region':'wrist','source':'synthetic test double','reference_label':'not a real case','permission_confirmed':True}
    def tearDown(self):self.tmp.cleanup()
    def test_default_scope(self):
        p,h=payload(self.case,self.root);self.assertFalse(p['pediatric']);self.assertFalse(p['segmentation']);self.assertEqual(len(h['primary']),64)
    def test_permission(self):
        with self.assertRaises(ValueError):payload({**self.case,'permission_confirmed':False},self.root)
    def test_pediatric_guard(self):
        with self.assertRaises(ValueError):payload({**self.case,'pediatric':True},self.root)
        self.assertTrue(payload({**self.case,'pediatric':True,'pediatric_verified':True},self.root)[0]['pediatric'])
    def test_pair_and_split_guards(self):
        with self.assertRaises(ValueError):payload({**self.case,'split_composite':True},self.root)
        with self.assertRaises(ValueError):payload({**self.case,'confirmed_positive':True},self.root)
    def test_bool_guard(self):
        with self.assertRaises(ValueError):payload({**self.case,'segmentation':'false'},self.root)
    def test_actual_http_contract_with_test_double(self):
        calls=[]
        class Fake(BaseHTTPRequestHandler):
            def reply(self,x):
                b=json.dumps(x).encode();self.send_response(200);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
            def do_GET(self):self.reply({'clinical_release':False,'device':'TEST_DOUBLE'})
            def do_POST(self):
                calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.reply({'findings':{},'detector_status':'skipped_scope','boxes':[]})
            def log_message(self,*a):pass
        ai=ThreadingHTTPServer(('127.0.0.1',0),Fake);thread=threading.Thread(target=ai.serve_forever,daemon=True);thread.start()
        m=self.root/'manifest.json';m.write_text(json.dumps({'cases':[self.case]}))
        port=ai.server_port
        try:
            self.assertEqual(run(m,self.root/'results',port),0)
            summary=json.loads((self.root/'results/summary.json').read_text());self.assertEqual(summary['health']['device'],'TEST_DOUBLE');self.assertIsNone(summary['cases'][0]['detection_candidate_count'])
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));webport=sock.getsockname()[1]
            proc=subprocess.Popen([sys.executable,str(ROOT/'serve.py'),'--port',str(webport),'--manifest',str(m),'--ai-port',str(port)],stdout=subprocess.PIPE)
            try:
                base=f'http://127.0.0.1:{webport}'
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(base+'/api/cases',timeout=1) as r:cases=json.load(r)
                        break
                    except OSError:time.sleep(.1)
                self.assertEqual(cases['cases'][0]['id'],'fixture')
                data=json.dumps({'id':'fixture'}).encode()
                req=urllib.request.Request(base+'/api/run',data=data,headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req) as r:self.assertEqual(json.load(r)['result']['detector_status'],'skipped_scope')
                self.assertEqual(len(calls),2)
                bad=urllib.request.Request(base+'/api/run',data=data,headers={'Content-Type':'application/json','Origin':'https://example.org'})
                with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(bad)
                self.assertEqual(e.exception.code,403)
                with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(base+'/../demo_runner.py')
                self.assertEqual(e.exception.code,404)
            finally:
                proc.terminate();proc.wait();proc.stdout.close()
        finally:ai.shutdown();ai.server_close();thread.join()
if __name__=='__main__':unittest.main()
