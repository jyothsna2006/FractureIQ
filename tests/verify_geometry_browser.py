"""Integrated Chrome regression, reviewed academic examples and GPU output parity."""
import argparse
import io
import json
import math
import os
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright, expect


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    measurements = {}
    parity = []
    checks = []
    errors = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ['FRACTUREIQ_CHROMIUM'], headless=True)
        print('Chrome',browser.version,flush=True)
        page = browser.new_page(viewport={'width':1440,'height':1000}, accept_downloads=True)
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('console',lambda message:errors.append(message.text) if message.type in ('error','warning') else None)
        page.on('response',lambda response:errors.append(f'{response.status} {response.url}') if response.status >= 400 else None)
        page.goto(args.url)
        expect(page.locator('#status')).to_contain_text('CUDA')

        def check(name):
            checks.append(name)
            print('PASS',name,flush=True)

        def button(name):
            return page.get_by_role('button',name=name,exact=True)

        def geo(name):
            return page.locator('#geo-'+name)

        def save_image(name):
            page.screenshot(path=str(out/name),full_page=True)

        sizes = [(1366,768),(1440,900),(1920,1080),(820,1180),(390,844)]

        def capture_sizes(prefix):
            for width,height in sizes:
                page.set_viewport_size({'width':width,'height':height})
                page.evaluate('window.scrollTo(0,0)')
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),(prefix,width)
                save_image(f'{prefix}-{width}x{height}.png')
            page.set_viewport_size({'width':1440,'height':900})

        def case(key):
            button('Demo cases').click()
            expect(page.locator('.demo-card')).to_have_count(17)
            with page.expect_response(lambda r:r.url.endswith('/analyze') and r.request.method=='POST',timeout=90000) as pending:
                page.locator('[data-case-id="'+key+'"]').click()
            response=pending.value
            assert response.ok
            result=response.json()
            expect(button('Open view in Geometry Lab')).to_be_enabled(timeout=60000)
            expect(page.locator('#caseSetup')).not_to_have_attribute('open','')
            observed=[result]+([result['second_result']] if 'second_result' in result else [])
            for index,view in enumerate(observed,1):
                prior=json.loads((args.baseline/key/f'view-{index}'/'prediction.json').read_text(encoding='utf-8'))
                for field in ('classification_status','detector_status','findings','boxes','image_size'):
                    assert view.get(field)==prior.get(field),(key,index,field)
                import base64
                mask=(args.baseline/key/f'view-{index}'/'predicted-mask.png').read_bytes()
                assert base64.b64decode(view['mask_png'])==mask,(key,index,'segmentation mask')
            parity.append({'case':key,'views_matched':len(observed),'checks':'classification, detection, subtype if available, native dimensions and exact frozen V4 PNG'})
            return result

        def open_geometry(label):
            button('Open view in Geometry Lab').click()
            expect(geo('source')).to_contain_text(label,timeout=60000)
            expect(geo('canvas')).to_be_visible()
            expect(geo('angle')).to_have_text('—')
            expect(geo('verified')).to_be_disabled()
            w,h=geo('canvas').evaluate('(c)=>[c.width,c.height]')
            box=geo('canvas').bounding_box()
            assert abs((box['width']/box['height'])/(w/h)-1)<.01,(box,w,h)

        def pick(tool, points):
            geo(tool).click()
            geo('canvas').scroll_into_view_if_needed()
            width,height=geo('canvas').evaluate('(c)=>[c.width,c.height]')
            bounds=geo('canvas').bounding_box()
            assert abs((bounds['width']/bounds['height'])/(width/height)-1)<.01
            for x,y in points:
                page.mouse.click(bounds['x']+x*bounds['width'],bounds['y']+y*bounds['height'])

        def choose_review():
            expect(geo('angle')).to_have_text('—')
            geo('verified').check()
            assert geo('angle').inner_text().endswith('°')

        def export_geometry(name):
            report = page.locator('.geometry-results .report-export')
            if not report.evaluate('(element)=>element.open'):
                report.locator('summary').click()
            with page.expect_download() as wait:
                geo('json').click()
            target=out/(name+'.json')
            wait.value.save_as(target)
            data=json.loads(target.read_text(encoding='utf-8'))
            assert not data['clinical_release']
            if data['reviewed']:
                def vector(axis):
                    p,q=axis['points_source_px']
                    delta=[b-a for a,b in zip(p,q)]
                    return [value/math.hypot(*delta) for value in delta]
                u,v=[vector(data['axes'][a]) for a in ('A','B')]
                expected=math.degrees(math.acos(min(1,abs(sum(a*b for a,b in zip(u,v))))))
                assert abs(expected-data['projected_acute_angle_deg'])<1e-8
                assert abs(expected-float(geo('angle').inner_text().rstrip('°')))<=.0051
            else:
                assert data['projected_acute_angle_deg'] is None
            return data

        def export_png(name, dimensions):
            with page.expect_download() as wait:
                geo('png').click()
            target=out/(name+'.png')
            wait.value.save_as(target)
            with Image.open(target) as image:
                assert image.format=='PNG' and list(image.size)==dimensions

        # Display a reference-matched real wrist before moving to geometry.
        case('wrist-02')
        capture_sizes('workbench')
        save_image('01-ai-wrist-prediction.png')
        button('Publisher reference').click()
        save_image('02-ai-wrist-reference.png')
        button('Prediction').click()
        expect(page.locator('#boxCanvas')).to_be_visible()
        page.locator('#boxes').click()
        expect(page.locator('#boxCanvas')).to_be_hidden()
        page.locator('#boxes').click()
        button('Mask only').click()
        expect(page.locator('#maskCanvas')).to_be_visible()
        button('Model input').click()
        expect(page.locator('#modelInput')).to_be_visible()
        button('Original').click()
        expect(page.locator('#maskCanvas')).to_be_hidden()
        button('Prediction').click()
        button('Presentation').click()
        expect(page.locator('body')).to_have_class('presentation')
        save_image('presentation-1440x900.png')
        button('Presentation').click()
        check('Original, prediction, reference, mask, model input, legend, and presentation mode')

        # Zoom/pan with a native-space mask export, including edit/undo/reset.
        page.locator('#zoomIn').click()
        page.locator('#zoomIn').click()
        page.locator('#pan').click()
        viewer = page.locator('#viewport')
        image = page.locator('#stage')
        initial = image.bounding_box()
        box=viewer.bounding_box()
        page.mouse.move(box['x']+box['width']*.55,box['y']+box['height']*.46)
        page.mouse.down()
        page.mouse.move(box['x']+box['width']*.55,box['y']+box['height']*.55,steps=5)
        page.mouse.up()
        assert abs(image.bounding_box()['y']-initial['y'])>4
        page.locator('#zoomOut').click()
        page.locator('#zoomFit').click()
        page.locator('#v4Overlay').check()
        page.locator('#radius').fill('11')
        page.locator('#opacity').fill('55')
        page.locator('#brush').click()
        stage=image.bounding_box()
        page.mouse.click(stage['x']+stage['width']*.47,stage['y']+stage['height']*.46)
        expect(page.locator('#undo')).to_be_enabled()
        page.locator('#erase').click()
        page.mouse.click(stage['x']+stage['width']*.47,stage['y']+stage['height']*.46)
        page.locator('#undo').click()
        page.locator('#reset').click()
        page.locator('#page-case .report-export summary').click()
        with page.expect_download() as mask_download:
            page.locator('#exportMask').click()
        assert mask_download.value.path().read_bytes()==(args.baseline/'wrist-02/view-1/predicted-mask.png').read_bytes()
        with page.expect_download() as case_download:
            page.locator('#exportJson').click()
        case_data=json.loads(case_download.value.path().read_text(encoding='utf-8'))
        assert not case_data['views'][0]['manual_review']['edited']
        page.locator('#warningsPanel summary').click()
        expect(page.locator('#warnings')).to_be_visible()
        check('AI zoom and pan, brush and eraser, undo and reset, native PNG and JSON export')

        button('Execution trace').click()
        for name in ('File decoding','V4 region proposals','Global segmentation','Tiled segmentation','ROI fusion','Coordinate restoration'):
            button(name).click()
            expect(page.locator('#traceImageTitle')).to_have_text(name)
            expect(page.locator('#traceImageTiming')).to_contain_text('ms measured')
        button('ROI fusion').click()
        expect(page.locator('#traceImage')).to_be_visible()
        save_image('pipeline-1440x900.png')
        button('Model evidence').click()
        expect(page.get_by_text('96.26%',exact=True)).to_be_visible()
        save_image('evidence-1440x900.png')
        button('Overview').click()
        button('Open workbench').click()
        button('Demo cases').click()
        page.locator('#demoFilter').select_option('elbow')
        expect(page.locator('.demo-card:visible')).to_have_count(3)
        page.locator('#demoFilter').select_option('forearm')
        expect(page.locator('.demo-card:visible')).to_have_count(4)
        page.locator('#demoFilter').select_option('wrist')
        expect(page.locator('.demo-card:visible')).to_have_count(10)
        page.locator('#demoFilter').select_option('')
        expect(page.locator('.demo-card:visible')).to_have_count(17)
        save_image('gallery-1440x900.png')
        button('Workbench').click()
        open_geometry('wrist-02')
        check('Live gallery, wrist eligibility, published reference and AI-to-geometry handoff')

        # Normal-label forearm with real FleXray bone masks supplied by the AI result.
        case('ortho-04')
        page.locator('#caseSetup summary').click()
        page.get_by_label('FleXray bone masks').check()
        with page.expect_response(lambda r:r.url.endswith('/analyze') and r.request.method=='POST',timeout=90000) as pending:
            button('Run inference').click()
        output=pending.value.json()
        assert output.get('anatomy_pngs',{}).get('radii')
        expect(button('Open view in Geometry Lab')).to_be_enabled(timeout=60000)
        open_geometry('ortho-04')
        geo('setup').locator('summary').click()
        geo('anatomy').select_option('radii')
        expect(geo('edgeDetail')).to_contain_text('FleXray anatomy',timeout=15000)
        assert geo('edgeCount').inner_text() != '0 px'
        geo('edgeOnly').click()
        save_image('03-fleXray-anatomical-outline.png')
        geo('overlay').click()
        pick('roiA',[(.27,.46),(.45,.63)])
        pick('roiB',[(.22,.66),(.34,.84)])
        pca=export_geometry('normal-pca-candidates')
        assert pca['boundary']['method']=='mask'
        assert pca['axes']['A'] and pca['axes']['B']
        with_roi=geo('canvas').evaluate('(canvas)=>canvas.toDataURL()')
        geo('showRois').uncheck()
        assert geo('canvas').evaluate('(canvas)=>canvas.toDataURL()') != with_roi
        geo('showRois').check()
        save_image('04-normal-pca-candidates.png')
        choose_review()
        measurements['normal_ortho04_pca'] = export_geometry('normal-pca-reviewed')
        save_image('04b-normal-pca-reviewed.png')
        pick('manualA',[(.342,.52),(.294,.65)])
        pick('manualB',[(.285,.69),(.273,.80)])
        choose_review()
        normal=export_geometry('normal-reviewed')
        measurements['normal_ortho04']=normal
        for control in ('showEdges','showAnatomy','showRois','showAxes','showLandmarks'):
            if not geo(control).is_enabled():
                # The ROI overlay is available on PCA axes, tested earlier.
                assert control=='showRois'
                continue
            previous=geo(control).is_checked()
            geo(control).set_checked(not previous)
            geo(control).set_checked(previous)
        geo('zoomIn').click()
        geo('zoomIn').click()
        geo('pan').click()
        canvas=geo('canvas')
        old=canvas.bounding_box()
        bounds=geo('viewport').bounding_box()
        page.mouse.move(bounds['x']+bounds['width']*.55,bounds['y']+bounds['height']*.48)
        page.mouse.down()
        page.mouse.move(bounds['x']+bounds['width']*.55,bounds['y']+bounds['height']*.62,steps=5)
        page.mouse.up()
        assert abs(canvas.bounding_box()['y']-old['y'])>5
        geo('zoomOut').click()
        moved=export_geometry('normal-after-viewport-change')
        assert moved['axes']==normal['axes'] and moved['projected_acute_angle_deg']==normal['projected_acute_angle_deg']
        geo('fit').click()
        capture_sizes('geometry')
        assert normal['source']['source_dimensions_px']==[1424,2970]
        assert normal['dimensions_px'][0]*normal['dimensions_px'][1] <= 4000000
        export_png('normal-reviewed-overlay',normal['dimensions_px'])
        save_image('05-normal-reviewed.png')
        geo('undo').click()
        expect(geo('angle')).to_have_text('—')
        assert not export_geometry('normal-after-undo')['reviewed']
        geo('clear').click()
        expect(geo('aState')).to_have_text('Not set')
        expect(geo('bState')).to_have_text('Not set')
        check('Anatomical boundary, two PCA axes, manual review, native mapping, undo and clear')

        # Same paired fracture study, different projection. These are operator
        # landmarks chosen from the local image, with no clinical angle reference.
        case('pair-midshaft')
        for view,coordinates in [
            ('front', ([(.51,.32),(.468,.455)],[(.401,.654),(.362,.799)])),
            ('side', ([(.465,.29),(.468,.454)],[(.506,.622),(.568,.749)])),
        ]:
            if view=='side':
                button('Workbench').click()
                button('Side (lateral)').click()
                expect(button('Open view in Geometry Lab')).to_be_enabled(timeout=30000)
            open_geometry('pair-midshaft')
            if view=='side':
                expect(geo('source')).to_contain_text('Side (lateral)')
            geo('compute').click()
            geo('opacity').fill('52')
            geo('original').click()
            expect(geo('original')).to_have_attribute('aria-pressed','true')
            geo('overlay').click()
            pick('manualA',coordinates[0])
            pick('manualB',coordinates[1])
            choose_review()
            record=export_geometry('midshaft-'+view+'-reviewed')
            measurements['pair_midshaft_'+view]=record
            export_png('midshaft-'+view+'-overlay',record['dimensions_px'])
            save_image('06-midshaft-'+view+'.png')
        assert abs(measurements['pair_midshaft_front']['projected_acute_angle_deg']-
                   measurements['pair_midshaft_side']['projected_acute_angle_deg'])>2
        check('Real front and lateral projected angles, opacity, Original view and PNG/JSON exports')

        # Cast and overlapping structures: keep PCA candidates unreviewed.
        case('wrist-04')
        open_geometry('wrist-04')
        geo('setup').locator('summary').click()
        geo('q').fill('90')
        expect(geo('qValue')).to_have_text('90%')
        geo('compute').click()
        pick('roiA',[(.23,.22),(.76,.55)])
        pick('roiB',[(.28,.57),(.76,.88)])
        ambiguous=export_geometry('obscured-wrist-unreviewed')
        measurements['obscured_wrist']=ambiguous
        expect(geo('angle')).to_have_text('—')
        save_image('07-obscured-wrist-unreviewed.png')
        check('A difficult positive example stays unreviewed; no fracture angle is displayed')

        # Exercise the CSS-to-image coordinate mapping at mobile width.
        for name,width,height in [('desktop',1440,1000),('tablet',820,1100),('mobile',390,844)]:
            page.set_viewport_size({'width':width,'height':height})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),name
            if name == 'mobile':
                controls=page.locator('.geometry-tools').bounding_box()
                picture=geo('canvas').bounding_box()
                assert 0 <= picture['y']-(controls['y']+controls['height']) < 40, 'Landmark controls remain adjacent to the mobile image'
            save_image('08-geometry-'+name+'.png')
        pick('manualA',[(.40,.59),(.42,.76)])
        expect(geo('aState')).to_have_text('Manual landmarks')
        geo('clear').click()
        expect(geo('aState')).to_have_text('Not set')
        check('Desktop, tablet and mobile sizing and mobile landmark coordinate mapping')

        # Verify standalone local raster selection in the integrated lab.
        uniform=out/'uniform.png'
        Image.new('RGB',(120,120),'gray').save(uniform)
        geo('file').set_input_files(str(uniform))
        expect(geo('source')).to_contain_text('uniform.png')
        geo('compute').click()
        expect(geo('edgeCount')).to_have_text('0 px')
        pick('roiA',[(.12,.12),(.88,.88)])
        expect(geo('error')).to_contain_text('Insufficient')
        bad=out/'bad-mask.png'
        Image.new('RGB',(50,60),'white').save(bad)
        geo('maskFile').set_input_files(str(bad))
        expect(geo('error')).to_contain_text('dimensions')
        binary=out/'binary.png'
        im=Image.new('L',(120,120),0)
        from PIL import ImageDraw
        ImageDraw.Draw(im).rectangle((52,15,65,105),fill=255)
        im.save(binary)
        geo('maskFile').set_input_files(str(binary))
        expect(geo('edgeDetail')).to_contain_text('User-supplied binary mask')
        if not geo('setup').evaluate('(element)=>element.open'):
            geo('setup').locator('summary').click()
        geo('fixture').click()
        if not geo('setup').evaluate('(element)=>element.open'):
            geo('setup').locator('summary').click()
        expect(geo('source')).to_contain_text('Synthetic')
        geo('method').select_option('mask')
        geo('compute').click()
        geo('canvas').focus()
        geo('manualA').click()
        geo('canvas').press('Escape')
        expect(geo('instruction')).to_have_text('Selection cancelled.')
        assert not errors,errors
        check('Local raster, mask rejection and acceptance, fixture, cancellation and clean console')
        page.set_viewport_size({'width':1440,'height':900})
        button('Demo cases').click()
        ids=page.locator('.demo-card').evaluate_all('(cards)=>cards.map(card=>card.dataset.caseId)')
        for key in ids:
            if key not in {row['case'] for row in parity}:
                case(key)
                print('GPU PARITY',key,flush=True)
        assert len(parity)==17 and sum(row['views_matched'] for row in parity)==20
        assert not errors,errors
        check('All 17 demo workflows, 20 fresh RTX views and archived-output parity')
        button('Workbench').click()
        page.locator('#caseSetup summary').click()
        button('Use my own images').click()
        expect(page.locator('#file')).to_be_enabled()
        page.locator('#file').set_input_files(str(uniform))
        page.locator('#second').set_input_files(str(uniform))
        page.locator('#split').check()
        page.locator('#run').click()
        expect(page.locator('#error')).to_contain_text('Choose separate files')
        page.locator('#split').uncheck()
        page.locator('#seg').uncheck()
        page.locator('#intermediates').uncheck()
        with page.expect_response(lambda r:r.url.endswith('/analyze') and r.request.method=='POST',timeout=30000) as wait:
            page.locator('#run').click()
        result=wait.value.json()
        assert result['classification_status']=='skipped_scope' and result['second_result']
        assert 'mask_png' not in result
        expect(page.locator('#openGeometry')).to_be_enabled()
        page.locator('#openGeometry').click()
        expect(geo('viewIdentity')).to_contain_text('Transferred')
        expect(geo('angle')).to_have_text('—')
        check('Manual upload, second view, split conflict, optional outputs and pediatric skip')
        dump(out/'geometry-verification.json',{'browser':browser.version,'passed':len(checks),'failed':0,'skipped':0,
             'checks':checks,'gpu_parity':parity,'measurements':measurements,'console':errors})
        browser.close()


if __name__ == '__main__':
    main()
