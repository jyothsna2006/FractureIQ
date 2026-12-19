"""Synthetic API contract checks. No patient data or trained weights."""
import base64,io,unittest
from PIL import Image
from fractureiq.app import analyze_request
class FakeEngine:
    def __init__(self):self.calls=[]
    def analyze(self,im,region,second=None,**opts):
        self.calls.append((im.size,second.size if second else None,opts))
        return {'image_size':list(im.size),'findings':{},'warnings':[],'boxes':[],'detector_status':'skipped_scope','classification_status':'skipped_scope','pipeline':[]}
def input_image(w=128,h=96):
    b=io.BytesIO();Image.new('L',(w,h),100).save(b,format='PNG')
    return {'name':'synthetic.png','base64':base64.b64encode(b.getvalue()).decode()}
class WorkbenchContract(unittest.TestCase):
    def test_single(self):
        e=FakeEngine();r=analyze_request(e,{'image':input_image(),'region':'wrist'})
        self.assertEqual(r['detector_status'],'skipped_scope');self.assertEqual(r['source_layout'],'single_view');self.assertNotIn('second_result',r)
    def test_two_views(self):
        e=FakeEngine();r=analyze_request(e,{'image':input_image(),'second':input_image(96,128),'region':'forearm','confirmed_positive':True})
        self.assertEqual(r['second_result']['image_size'],[96,128]);self.assertEqual(e.calls[0][1],(96,128));self.assertTrue(e.calls[0][2]['confirmed_positive']);self.assertIsNone(e.calls[1][1]);self.assertFalse(e.calls[1][2]['confirmed_positive'])
    def test_split(self):
        e=FakeEngine();r=analyze_request(e,{'image':input_image(129,96),'region':'wrist','split_composite':True})
        self.assertEqual(r['image_size'],[64,96]);self.assertEqual(r['second_result']['image_size'],[65,96])
    def test_conflict(self):
        with self.assertRaises(ValueError):analyze_request(FakeEngine(),{'image':input_image(),'second':input_image(),'region':'wrist','split_composite':True})
    def test_boolean(self):
        with self.assertRaises(ValueError):analyze_request(FakeEngine(),{'image':input_image(),'region':'wrist','split_composite':'true'})
if __name__=='__main__':unittest.main()
