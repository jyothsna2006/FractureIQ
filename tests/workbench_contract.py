"""Synthetic API contract checks. No patient data or trained weights."""
import base64,io,unittest
import numpy as np
from PIL import Image
from fractureiq.app import analyze_request, read_image
from fractureiq.data import audit
from fractureiq.inference import Engine, PipelineTrace
class FakeEngine:
    def __init__(self):self.calls=[]
    def analyze(self,im,region,second=None,**opts):
        self.calls.append((im.size,second.size if second else None,opts))
        return {'image_size':list(im.size),'findings':{},'warnings':[],'boxes':[],'detector_status':'skipped_scope','classification_status':'skipped_scope','pipeline':[]}
def input_image(w=128,h=96):
    return pack_image(Image.new('L',(w,h),100))

def pack_image(image, **options):
    b=io.BytesIO();image.save(b,format='PNG',**options)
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

    def test_invalid_second_input_is_not_discarded(self):
        for second in ({}, False, [], '', {'base64': 1}):
            with self.subTest(second=second), self.assertRaisesRegex(ValueError, 'Invalid second'):
                analyze_request(FakeEngine(), {'image': input_image(), 'second': second, 'region': 'wrist'})

    def test_null_second_preserves_single_view(self):
        result = analyze_request(FakeEngine(), {'image': input_image(), 'second': None, 'region': 'wrist'})
        self.assertEqual(result['source_layout'], 'single_view')

    def test_invalid_dicom_is_a_validation_error(self):
        with self.assertRaisesRegex(ValueError, 'DICOM header'):
            read_image(b'not a DICOM file', 'invalid.dcm')

    def test_raster_orientation_is_applied(self):
        image = Image.new('L', (96, 64))
        exif = image.getexif()
        exif[274] = 6
        encoded = pack_image(image, exif=exif)
        decoded = read_image(base64.b64decode(encoded['base64']), encoded['name'])
        self.assertEqual(decoded.size, (64, 96))

    def test_split_high_depth_before_windowing(self):
        left = np.tile(np.arange(64, dtype=np.uint16) + 150, (64, 1))
        right = left + 7000
        composite = pack_image(Image.fromarray(np.hstack([left, right])))
        result = analyze_request(FakeEngine(), {'image': composite, 'region': 'wrist', 'split_composite': True})
        separate = [analyze_request(FakeEngine(), {'image': pack_image(Image.fromarray(panel)), 'region': 'wrist'})
                    for panel in (left, right)]
        self.assertEqual(result['preview_png'], separate[0]['preview_png'])
        self.assertEqual(result['second_result']['preview_png'], separate[1]['preview_png'])

    def test_flexray_rejects_excessive_padded_dimensions(self):
        engine = Engine(device='cpu')
        with self.assertRaisesRegex(ValueError, 'padded square'):
            engine.flexray(Image.new('L', (5000, 32)))
        self.assertIsNone(engine.anatomy)

    def test_split_trace_records_shared_work_once(self):
        result = analyze_request(FakeEngine(), {'image': input_image(129, 96), 'region': 'wrist', 'split_composite': True})
        self.assertEqual(result['pipeline'][1]['stage'], 'Confirmed midpoint split')
        stage = result['second_result']['pipeline'][0]
        self.assertEqual(stage['status'], 'shared')
        self.assertNotIn('elapsed_ms', stage)

    def test_trace_bounds_preview_and_skipped_time(self):
        trace = PipelineTrace(previews=True)
        trace.step('Example completed stage', 'Synthetic fixture', preview=lambda: Image.new('L', (768, 384)))
        trace.step('Example skipped stage', 'Synthetic fixture', status='skipped')
        self.assertEqual(trace.stages[0]['preview'].size, (384, 192))
        self.assertGreaterEqual(trace.stages[0]['elapsed_ms'], 0)
        self.assertNotIn('elapsed_ms', trace.stages[1])

    def test_audit_rejects_unverified_license(self):
        self.assertEqual(audit([{'_line': 1, 'source': 'synthetic', 'split': 'train', 'license_verified': False}])['errors'],
                         [{'line': 1, 'error': 'source/license/split required'}])

if __name__=='__main__':unittest.main()
