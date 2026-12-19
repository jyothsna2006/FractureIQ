from pathlib import Path
import os, subprocess,sys,time,json,urllib.request,tempfile
from playwright.sync_api import expect, sync_playwright
ROOT=Path(__file__).resolve().parents[1]
PORT=18766
server=subprocess.Popen([sys.executable,str(ROOT/'serve.py'),'--port',str(PORT)],stdout=subprocess.PIPE)
try:
    for _ in range(40):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/',timeout=1).close();break
        except OSError:time.sleep(.1)
    with sync_playwright() as p:
        executable = os.environ.get('FRACTUREIQ_CHROMIUM')
        if executable is None and Path('/usr/bin/chromium').exists():
            executable = '/usr/bin/chromium'
        browser=p.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto(f'http://127.0.0.1:{PORT}')
        page.get_by_role('button',name='Load synthetic geometry fixture').click()
        page.locator('#method').select_option('mask')
        page.locator('#compute').click()
        assert 'px' in page.locator('#edgeCount').inner_text()
        def pick(button,points):
            page.locator(button).click()
            page.locator('#canvas').scroll_into_view_if_needed()
            rect=page.locator('#canvas').bounding_box()
            dims=page.locator('#canvas').evaluate('(c)=>[c.width,c.height]')
            for x,y in points:page.mouse.click(rect['x']+rect['width']*x/dims[0],rect['y']+rect['height']*y/dims[1])
        pick('#roiA',[(140,68),(220,235)])
        pick('#roiB',[(145,280),(295,495)])
        assert page.locator('#angle').inner_text()=='—'
        page.locator('#verified').check()
        angle=float(page.locator('#angle').inner_text().rstrip('°'))
        assert abs(angle-18.0286)<2,angle
        page.screenshot(path=str(ROOT/'evidence/desktop-pca.png'),full_page=True)
        page.locator('#undo').click()
        assert page.locator('#angle').inner_text()=='—'
        pick('#manualB',[(186,280),(255,492)])
        assert page.locator('#angle').inner_text()=='—'
        page.locator('#verified').check()
        page.locator('#edgeOnly').click()
        assert 'active' in page.locator('#edgeOnly').get_attribute('class')
        page.locator('#overlay').click()
        with page.expect_download() as d:page.locator('#json').click()
        data=json.loads(Path(d.value.path()).read_text())
        assert data['source']['type']=='synthetic_fixture' and data['reviewed'] and not data['clinical_release']
        with page.expect_download() as d:page.locator('#png').click()
        assert Path(d.value.path()).read_bytes().startswith(b'\x89PNG')
        page.locator('#clear').click()
        assert page.locator('#angle').inner_text()=='—'
        pick('#manualA',[(180,60),(180,242)])
        pick('#manualB',[(186,280),(255,492)])
        page.locator('#verified').check()
        manual=float(page.locator('#angle').inner_text().rstrip('°'))
        assert abs(manual-18.0286)<.5,manual
        for width,height in [(1366,768),(768,1024),(390,844)]:
            page.set_viewport_size({'width':width,'height':height})
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
            page.screenshot(path=str(ROOT/f'evidence/view-{width}.png'),full_page=True)
        # Exercise actual upload pathway with a generated, opaque non-patient PNG.
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'uniform.png';Image.new('RGB',(100,100),'gray').save(f)
            page.locator('#file').set_input_files(str(f))
            expect(page.locator('#source')).to_contain_text('uniform.png')
            page.locator('#compute').click()
            assert page.locator('#edgeCount').inner_text()=='0 px'
            pick('#roiA',[(5,5),(90,90)])
            expect(page.locator('#error')).to_contain_text('Insufficient')
            m=Path(tmp)/'bad-mask.png';Image.new('RGB',(40,40),'white').save(m)
            page.locator('#maskFile').set_input_files(str(m))
            expect(page.locator('#error')).to_contain_text('dimensions')
        assert not errors,errors
        browser.close()
        report={'browser':'Chromium','synthetic_pca_angle_deg':angle,'manual_angle_deg':manual,'expected_deg':18.02860258961297,'viewports':[1440,1366,768,390],'console_errors':errors,'result':'PASS','scope':'Synthetic geometry and interaction only; no AI or patient evaluation'}
        (ROOT/'evidence/browser_results.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report))
finally:
    server.terminate();server.wait(timeout=10)
