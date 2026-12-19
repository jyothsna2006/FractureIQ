'use strict';

const $ = id => document.getElementById(id);
const viewport = $('viewport');
const stage = $('stage');
const imageCanvas = $('imageCanvas');
const maskCanvas = $('maskCanvas');
const boxCanvas = $('boxCanvas');
const referenceCanvas = $('referenceCanvas');
const referenceContext = referenceCanvas.getContext('2d', { willReadFrequently: true });
const imageContext = imageCanvas.getContext('2d');
const maskContext = maskCanvas.getContext('2d', { willReadFrequently: true });
const boxContext = boxCanvas.getContext('2d');
const modelInput = $('modelInput');
const mobile = matchMedia('(max-width: 620px)');
const layerIds = { overlay: 'overlayLayer', original: 'originalLayer', mask: 'maskLayer', input: 'inputLayer', reference: 'referenceLayer' };
const titles = { case: 'Radiograph workbench', overview: 'Overview', workflow: 'Execution trace', evidence: 'Model evidence', demo: 'Demo cases', geometry: 'Geometry Lab' };
const demoInputIds = new Set(['file', 'second', 'region', 'pediatric', 'confirmed', 'split']);
let results = [];
let active = 0;
let layout = null;
let layer = 'overlay';
let tool = 'draw';
let boxesVisible = true;
let originalMask = null;
let imageReady = false;
let inputReady = false;
let revision = 0;
let busy = false;
let rendering = false;
let gesture = null;
let zoom = 1;
let offset = { x: 0, y: 0 };
let activeDemo = null;
let demoFiles = [];
let galleryLoaded = false;
let galleryLoading = false;
let demoLoading = false;

const presentation = $('presentation');
presentation.onclick = () => {
    const active = document.body.classList.toggle('presentation');
    presentation.setAttribute('aria-pressed', String(active));
};

$('demoFilter').onchange = filterGallery;

function filterGallery() {
    const region = $('demoFilter').value;
    const cards = [...$('demoGrid').querySelectorAll('.demo-card')];
    for (const card of cards) card.hidden = Boolean(region && card.dataset.region !== region);
    if (cards.length) {
        const shown = cards.filter(card => !card.hidden);
        $('demoStatus').textContent = shown.length + ' of ' + cards.length + ' cases · ' +
            shown.reduce((count, card) => count + Number(card.dataset.views), 0) + ' radiographs';
    }
}

function selected() {
    return results[active];
}

function navigate(key) {
    for (const name of Object.keys(titles)) $('page-' + name).hidden = name !== key;
    for (const button of document.querySelectorAll('nav [data-page]')) {
        if (button.dataset.page === key) button.setAttribute('aria-current', 'page');
        else button.removeAttribute('aria-current');
    }
    $('pageTitle').textContent = titles[key];
    $('pageTitle').focus({ preventScroll: true });
    window.scrollTo(0, 0);
    if (key === 'demo') loadGallery();
}

for (const button of document.querySelectorAll('[data-page], [data-go]')) {
    button.onclick = () => navigate(button.dataset.page || button.dataset.go);
}

function error(message = '') {
    $('error').textContent = message;
    $('error').hidden = !message;
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('Cannot display this image.'));
        image.src = src;
    });
}

function pngUrl(encoded) {
    return 'data:image/png;base64,' + encoded;
}

function assetUrl(name) {
    return '/demo-cases/assets/' + encodeURIComponent(name);
}

function syncSetupControls() {
    for (const element of document.querySelectorAll('.setup-fields input, .setup-fields select')) {
        element.disabled = busy || (!!activeDemo && demoInputIds.has(element.id));
    }
    $('demoSetup').hidden = !activeDemo;
    $('demoSetupTitle').textContent = activeDemo ? activeDemo.id + ' · ' + activeDemo.title : '';
    $('leaveDemo').disabled = busy;
    for (const id of ['file','second','split']) $(id).closest('label').hidden = !!activeDemo;
}

async function loadGallery() {
    if (galleryLoaded || galleryLoading) return;
    galleryLoading = true;
    $('demoStatus').textContent = 'Loading local cases…';
    try {
        const response = await fetch('/demo-cases');
        if (!response.ok) throw new Error('The local demo library could not be loaded.');
        const cases = await response.json();
        const viewCount = cases.reduce((total, entry) => total + entry.views.length, 0);
        $('demoStatus').textContent = cases.length ? cases.length + ' cases · ' + viewCount + ' radiographs' : 'No local cases are installed.';
        for (const entry of cases) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'demo-card';
            button.dataset.caseId = entry.id;
            button.dataset.region = entry.region;
            button.dataset.views = entry.views.length;
            const thumbnail = document.createElement('img');
            thumbnail.src = assetUrl(entry.views[0].thumbnail || entry.views[0].image);
            thumbnail.alt = '';
            thumbnail.loading = 'lazy';
            const content = document.createElement('span');
            content.className = 'demo-caption';
            const title = document.createElement('strong');
            title.textContent = entry.title;
            const source = document.createElement('small');
            source.textContent = entry.id + ' · ' + entry.dataset + (entry.views.length > 1 ? ' · two views' : '');
            const reference = document.createElement('small');
            reference.className = 'demo-ref';
            reference.textContent = entry.case_label;
            content.append(source, title, reference);
            button.append(thumbnail, content);
            button.onclick = () => startDemo(entry);
            $('demoGrid').append(button);
        }
        galleryLoaded = true;
        filterGallery();
    } catch (failure) {
        $('demoStatus').textContent = failure.message;
    } finally {
        galleryLoading = false;
    }
}

async function startDemo(entry) {
    if (busy || demoLoading) return;
    demoLoading = true;
    $('demoStatus').textContent = 'Loading ' + entry.title + '…';
    const buttons = [...$('demoGrid').querySelectorAll('button')];
    for (const button of buttons) button.disabled = true;
    try {
        const files = await Promise.all(entry.views.map(async view => {
            const response = await fetch(assetUrl(view.image));
            if (!response.ok) throw new Error('A demo radiograph is missing.');
            return new File([await response.blob()], view.image);
        }));
        activeDemo = entry;
        demoFiles = files;
        $('region').value = entry.region;
        $('pediatric').checked = entry.pediatric_wrist === true;
        $('confirmed').checked = Boolean(entry.paired_subtype) && files.length === 2;
        $('split').checked = false;
        $('seg').checked = true;
        $('anatomy').checked = false;
        $('intermediates').checked = true;
        $('v4Overlay').checked = false;
        updateOptions();
        syncSetupControls();
        navigate('case');
        await runInference();
        filterGallery();
    } catch (failure) {
        $('demoStatus').textContent = failure.message;
    } finally {
        demoLoading = false;
        for (const button of buttons) button.disabled = false;
    }
}

$('leaveDemo').onclick = () => {
    if (busy) return;
    activeDemo = null;
    demoFiles = [];
    for (const id of ['file','second']) $(id).value = '';
    $('pediatric').checked = false;
    $('confirmed').checked = false;
    $('v4Overlay').checked = true;
    updateOptions();
    syncSetupControls();
    previewFile();
};

function updateControls() {
    const view = selected();
    const hasMask = imageReady && !!originalMask;
    const edit = hasMask && (layer === 'mask' || (layer === 'overlay' && $('v4Overlay').checked)) && !busy && !rendering;
    const canInspect = imageReady && !busy && !rendering;
    const canExport = !!view && canInspect && !gesture;

    $('maskLayer').disabled = !hasMask || !canInspect;
    $('inputLayer').disabled = !inputReady || !canInspect;
    $('referenceLayer').hidden = !selected()?.reference;
    $('referenceLayer').disabled = !selected()?.referenceReady || !canInspect;
    $('v4OverlayControl').hidden = !hasMask;
    for (const [key, id] of Object.entries(layerIds)) {
        $(id).setAttribute('aria-pressed', String(key === layer));
    }
    $('brush').disabled = !edit;
    $('erase').disabled = !edit;
    $('radius').disabled = !edit;
    $('opacity').disabled = !hasMask || layer !== 'overlay' || !$('v4Overlay').checked || !canInspect;
    $('undo').disabled = !edit || !view?.history.length || !!gesture;
    $('reset').disabled = !edit || !view?.reviewed || !!gesture;
    $('boxes').disabled = view?.data.detector_status !== 'executed' || layer !== 'overlay' || !canInspect;
    $('exportMask').disabled = !hasMask || !canExport;
    $('exportJson').disabled = !canExport;
    $('openGeometry').disabled = !canExport;
    $('page-case').dataset.image = String(imageReady);
    $('studyIdentity').textContent = view ? (activeDemo ? activeDemo.id + ' · ' + activeDemo.dataset + ' · ' : '') + view.data.view_label :
        activeDemo?.title || (imageReady ? 'Local radiograph' : 'No study loaded');
    const legends = {
        prediction: layer === 'overlay' && boxesVisible && view?.data.detector_status === 'executed',
        reference: layer === 'reference' && view?.referenceReady,
        mask: hasMask && (layer === 'mask' || (layer === 'overlay' && $('v4Overlay').checked))
    };
    for (const entry of $('imageLegend').querySelectorAll('[data-legend]')) {
        entry.hidden = !legends[entry.dataset.legend];
    }
    $('zoomOut').disabled = !canInspect || zoom === 1;
    $('zoomIn').disabled = !canInspect || zoom === 8;
    $('zoomFit').disabled = !canInspect || (zoom === 1 && offset.x === 0 && offset.y === 0);
    $('pan').disabled = !canInspect || zoom === 1;
    $('pan').setAttribute('aria-pressed', String(tool === 'pan'));
    $('brush').setAttribute('aria-pressed', String(tool === 'draw'));
    $('erase').setAttribute('aria-pressed', String(tool === 'erase'));
    const effectiveTool = gesture?.kind === 'pan' ? 'panning' : tool === 'pan' && zoom > 1 ? 'pan' : edit && tool !== 'pan' ? tool : '';
    viewport.dataset.tool = effectiveTool;
    viewport.classList.toggle('has-image', imageReady && !!effectiveTool);
}

function fitStage() {
    if (!imageReady) return;
    const width = layer === 'input' ? 512 : imageCanvas.width;
    const height = layer === 'input' ? 512 : imageCanvas.height;
    const fit = Math.min((viewport.clientWidth - 20) / width, (viewport.clientHeight - 20) / height);
    const shownWidth = width * fit * zoom;
    const shownHeight = height * fit * zoom;
    const xBound = Math.max(0, (shownWidth - viewport.clientWidth) / 2);
    const yBound = Math.max(0, (shownHeight - viewport.clientHeight) / 2);
    offset.x = Math.max(-xBound, Math.min(xBound, offset.x));
    offset.y = Math.max(-yBound, Math.min(yBound, offset.y));
    stage.style.width = shownWidth + 'px';
    stage.style.height = shownHeight + 'px';
    stage.style.transform = 'translate(calc(-50% + ' + offset.x + 'px), calc(-50% + ' + offset.y + 'px))';
    $('zoomLevel').value = zoom === 1 ? 'Fit' : Math.round(zoom * 100) + '%';
}

function resetViewport() {
    zoom = 1;
    offset = { x: 0, y: 0 };
    if (tool === 'pan') tool = 'draw';
    $('zoomLevel').value = 'Fit';
    fitStage();
}

function applyLayer(next) {
    const input = next === 'input';
    layer = next;
    imageCanvas.hidden = input || next === 'mask';
    maskCanvas.hidden = next !== 'mask' && (next !== 'overlay' || !$('v4Overlay').checked);
    boxCanvas.hidden = next !== 'overlay' || !boxesVisible;
    referenceCanvas.hidden = next !== 'reference';
    modelInput.hidden = !input;
    maskCanvas.style.opacity = next === 'mask' ? '1' : String(Number($('opacity').value) / 100);
    fitStage();
    updateControls();
}

$('v4Overlay').onchange = () => applyLayer(layer);

for (const [key, id] of Object.entries(layerIds)) {
    $(id).onclick = () => {
        if (gesture || rendering) return;
        const differentGeometry = key === 'input' || layer === 'input';
        applyLayer(key);
        if (differentGeometry) {
            resetViewport();
            updateControls();
        }
    };
}

function changeZoom(next, center) {
    const previous = zoom;
    zoom = Math.max(1, Math.min(8, next));
    if (center && zoom !== previous) {
        const bounds = viewport.getBoundingClientRect();
        const x = center.clientX - bounds.left - bounds.width / 2;
        const y = center.clientY - bounds.top - bounds.height / 2;
        offset.x = x + (offset.x - x) * zoom / previous;
        offset.y = y + (offset.y - y) * zoom / previous;
    }
    if (zoom === 1) resetViewport();
    fitStage();
    updateControls();
}

$('zoomOut').onclick = () => changeZoom(zoom / 1.5);
$('zoomIn').onclick = () => changeZoom(zoom * 1.5);
$('zoomFit').onclick = () => { resetViewport(); updateControls(); };
viewport.addEventListener('wheel', event => {
    if (!imageReady || busy || rendering || gesture || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    changeZoom(zoom * (event.deltaY < 0 ? 1.2 : 1 / 1.2), event);
}, { passive: false });
new ResizeObserver(() => { if (viewport.clientWidth > 20) fitStage(); }).observe(viewport);

function drawImage(image) {
    for (const canvas of [imageCanvas, maskCanvas, boxCanvas, referenceCanvas]) {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
    }
    imageContext.drawImage(image, 0, 0);
    $('dimensions').textContent = image.naturalWidth + ' × ' + image.naturalHeight + ' px';
    $('empty').hidden = true;
    stage.hidden = false;
    imageReady = true;
    resetViewport();
}

async function renderReference(view, version) {
    const reference = view.reference;
    if (!reference) return;
    try {
        if (reference.reference_mask) {
            const mask = await loadImage(assetUrl(reference.reference_mask));
            if (version !== revision) return;
            if (mask.naturalWidth !== imageCanvas.width || mask.naturalHeight !== imageCanvas.height) {
                throw new Error('Publisher mask dimensions differ from the radiograph.');
            }
            referenceContext.drawImage(mask, 0, 0);
            // Source masks are opaque grayscale. Apply mask intensity as overlay alpha.
            const pixels = referenceContext.getImageData(0, 0, referenceCanvas.width, referenceCanvas.height);
            for (let p = 0; p < pixels.data.length; p += 4) {
                const foreground = pixels.data[p] > 127;
                pixels.data[p] = 100;
                pixels.data[p + 1] = 219;
                pixels.data[p + 2] = 253;
                pixels.data[p + 3] = foreground ? 135 : 0;
            }
            referenceContext.putImageData(pixels, 0, 0);
        }
        const {width, height} = referenceCanvas;
        referenceContext.strokeStyle = '#f5c380';
        const line = Math.max(3, width / 200);
        for (const [a,b,c,d] of reference.boxes || []) {
            referenceContext.strokeStyle = '#111821';
            referenceContext.lineWidth = line * 2;
            referenceContext.strokeRect(a*width, b*height, (c-a)*width, (d-b)*height);
            referenceContext.strokeStyle = '#f5c380';
            referenceContext.lineWidth = line;
            referenceContext.strokeRect(a*width, b*height, (c-a)*width, (d-b)*height);
        }
        view.referenceReady = reference.reference_mask !== null || reference.boxes !== null;
    } catch (failure) {
        view.referenceError = failure.message;
    }
}
function drawBoxes(boxes) {
    const { width, height } = boxCanvas;
    const line = Math.max(3, width / 200);
    const textSize = Math.max(16, width / 40);
    boxContext.font = '650 ' + textSize + 'px system-ui';
    boxContext.lineJoin = 'round';
    for (const candidate of boxes) {
        const [x0, y0, x1, y1] = candidate.box;
        const rectangle = [x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height];
        boxContext.strokeStyle = '#111821';
        boxContext.lineWidth = line * 2;
        boxContext.strokeRect(...rectangle);
        boxContext.strokeStyle = '#83e3ed';
        boxContext.lineWidth = line;
        boxContext.strokeRect(...rectangle);
        const label = candidate.score.toFixed(2);
        const x = Math.min(rectangle[0], width - boxContext.measureText(label).width - 6);
        const y = Math.max(textSize + 2, rectangle[1] - 4);
        boxContext.fillStyle = '#111821';
        boxContext.fillRect(x, y-textSize, boxContext.measureText(label).width + 6, textSize + 3);
        boxContext.fillStyle = '#b4f6ff';
        boxContext.fillText(label, x+3, y);
    }
}

function drawMask(image, view) {
    if (image.naturalWidth !== maskCanvas.width || image.naturalHeight !== maskCanvas.height) {
        throw new Error('Mask is unavailable because its dimensions differ from the radiograph.');
    }
    const context = maskContext;
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    for (let index = 0; index < pixels.data.length; index += 4) {
        const foreground = pixels.data[index] > 127;
        pixels.data[index] = 255;
        pixels.data[index + 1] = 103;
        pixels.data[index + 2] = 119;
        pixels.data[index + 3] = foreground ? 255 : 0;
    }
    context.putImageData(pixels, 0, 0);
    originalMask = pixels;
    if (view.reviewed) context.putImageData(view.reviewed, 0, 0);
}

function displayEmpty(message) {
    stage.hidden = true;
    $('empty').textContent = message;
    $('empty').hidden = false;
    $('dimensions').textContent = 'No image';
    imageReady = false;
    inputReady = false;
    modelInput.removeAttribute('src');
    originalMask = null;
    for (const canvas of [imageCanvas, maskCanvas, boxCanvas, referenceCanvas]) {
        canvas.width = 1;
        canvas.height = 1;
    }
    resetViewport();
    updateControls();
}

function clearResults() {
    window.dispatchEvent(new Event('fractureiq:geometry-clear'));
    revision += 1;
    rendering = false;
    results = [];
    active = 0;
    layout = null;
    gesture = null;
    $('viewTabs').hidden = true;
    $('traceViewTabs').hidden = true;
    $('findings').replaceChildren();
    $('experimentalPanel').hidden = true;
    $('referencePanel').hidden = true;
    $('warnings').replaceChildren();
    $('warningsPanel').hidden = true;
    $('editStatus').textContent = '';
    $('trace').replaceChildren();
    $('traceStatus').textContent = 'Run a case to see the measured stages.';
    setTracePreview();
    displayEmpty('Choose a radiograph to preview it here.');
    return revision;
}

$('openGeometry').onclick = () => {
    const view = selected()?.data;
    if (!view?.preview_png || rendering || busy) return;
    const label = activeDemo ? activeDemo.id + ' · ' + activeDemo.dataset + ' · ' + view.view_label : view.view_label;
    window.dispatchEvent(new CustomEvent('fractureiq:geometry-open', {
        detail: {
            url: pngUrl(view.preview_png),
            anatomy: view.anatomy_pngs || {},
            source: {
                type: 'workbench_view', label, view: view.view_label, region: view.region,
                demo_case: activeDemo?.id || null, source_dataset: activeDemo?.dataset || null
            }
        }
    }));
    navigate('geometry');
};

async function previewFile() {
    error();
    const version = clearResults();
    const file = demoFiles[0] || $('file').files[0];
    if (!file) return;
    if (file.size > 12 * 1024 * 1024) {
        error('Each image must be 12 MiB or smaller.');
        return;
    }
    const url = URL.createObjectURL(file);
    try {
        const image = await loadImage(url);
        if (version !== revision) return;
        if (Math.min(image.naturalWidth, image.naturalHeight) < 32 || image.naturalWidth * image.naturalHeight > 20_000_000) {
            throw new Error('Image is outside the preview size limit.');
        }
        drawImage(image);
        applyLayer('overlay');
    } catch {
        if (version === revision) displayEmpty('Preview unavailable. Run inference to let the backend decode the file.');
    } finally {
        URL.revokeObjectURL(url);
    }
}

function updateOptions() {
    const region = $('region').value;
    $('wristOptions').hidden = region !== 'wrist';
    $('forearmOptions').hidden = region !== 'forearm';
    $('eligibility').textContent = $('pediatric').checked ? '' : 'Wrist classification and detection require confirmation.';
}

for (const id of ['file', 'second', 'region', 'pediatric', 'confirmed', 'split', 'seg', 'anatomy', 'intermediates']) {
    $(id).onchange = () => {
        if (id === 'file') {
            $('pediatric').checked = false;
            $('confirmed').checked = false;
        }
        if (id === 'second' || id === 'split') $('confirmed').checked = false;
        updateOptions();
        previewFile();
    };
}

function item(label, value, detail, target = 'findings') {
    const row = document.createElement('div');
    row.className = 'finding';
    for (const [tag, text, className] of [['span', label, 'hint'], ['strong', value, ''], ['span', detail, 'hint']]) {
        const element = document.createElement(tag);
        element.textContent = text;
        element.className = className;
        row.append(element);
    }
    $(target).append(row);
}

function showFindings(data) {
    $('findings').replaceChildren();
    $('warnings').replaceChildren();
    const classification = data.findings.fracture_classification;
    if (classification) {
        const threshold = classification.threshold.toFixed(3);
        const status = classification.model_positive ? 'At or above' : 'Below';
        const score = classification.score;
        const rounded = (100 * score).toFixed(1);
        const displayScore = rounded === '100.0' && score < 1 ? '>99.9%' :
            rounded === '0.0' && score > 0 ? '<0.1%' : rounded + '%';
        item('Fracture model score', displayScore, status + ' threshold ' + threshold + ' · ' + classification.scope);
    } else {
        item('Classification', 'Skipped', 'Pediatric wrist eligibility was unconfirmed.');
    }
    const subtype = data.findings.fracture_subtype;
    if (subtype) item('Paired subtype', subtype.class, subtype.scope);
    if (data.detector_status === 'executed') {
        item('Detection candidates', String(data.boxes.length), 'Object score threshold 0.5.');
    } else {
        item('Detection', 'Skipped', data.detector_status === 'skipped_scope' ? 'Pediatric wrist eligibility was unconfirmed.' : 'No qualified forearm detector.');
    }
    $('experimentalFindings').replaceChildren();
    $('experimentalPanel').hidden = !data.mask_png && !data.anatomy_pngs;
    if (data.mask_png) item('V4 mask', data.findings.segmentation.foreground_pixels + ' px', 'Output at threshold 0.5.', 'experimentalFindings');
    if (data.anatomy_pngs) item('FleXray', Object.keys(data.anatomy_pngs).length + ' labels', 'Bone masks are available in the case export.', 'experimentalFindings');
    const view = selected();
    $('referencePanel').hidden = !view.reference;
    if (view.reference) {
        $('referenceLabel').textContent = view.reference.label;
        const paired = activeDemo.paired_subtype ? ' Paired reference: ' + activeDemo.paired_subtype + '.' : '';
        $('referenceDetail').textContent = activeDemo.dataset + ' · ' + activeDemo.age_note + '. ' + activeDemo.source_note + paired + (view.referenceError ? ' ' + view.referenceError : '');
    }
    const notes = [...data.warnings];
    if (layout === 'explicit_equal_halves') notes.unshift('Verify that each midpoint crop contains a complete view.');
    for (const text of notes) {
        const note = document.createElement('li');
        note.textContent = text;
        $('warnings').append(note);
    }
    $('warningsPanel').hidden = !notes.length;
}

function setTracePreview(stageInfo) {
    const preview = $('traceImage');
    preview.hidden = !stageInfo?.preview_png;
    $('traceImageTitle').textContent = stageInfo?.stage || 'Stage previews';
    $('traceImageDetail').textContent = stageInfo?.detail || 'Select a stage to inspect its measured work.';
    $('traceImageTiming').textContent = stageInfo?.status === 'completed' ?
        stageInfo.elapsed_ms.toFixed(1) + ' ms measured' :
        stageInfo ? (stageInfo.status === 'shared' ? 'Shared with primary view' : 'Skipped for this view') : '';
    if (stageInfo?.preview_png) {
        preview.src = pngUrl(stageInfo.preview_png);
        preview.alt = stageInfo.stage + ' output';
    } else {
        preview.removeAttribute('src');
        preview.alt = '';
    }
}

function showTrace(data) {
    $('trace').replaceChildren();
    setTracePreview();
    let time = 0;
    let first = null;
    for (const entry of data.pipeline) {
        const row = document.createElement('div');
        row.className = 'trace-row';
        const name = document.createElement('button');
        name.textContent = entry.stage;
        name.type = 'button';
        name.setAttribute('aria-pressed','false');
        name.onclick = () => {
            for (const button of $('trace').querySelectorAll('button')) button.setAttribute('aria-pressed', String(button === name));
            setTracePreview(entry);
        };
        if (entry.preview_png && !first) first = name;
        const status = document.createElement('span');
        status.className = 'trace-state ' + entry.status;
        status.textContent = entry.status === 'completed' ? entry.elapsed_ms.toFixed(1) + ' ms' : entry.status === 'shared' ? 'Shared' : 'Skipped';
        if (entry.status === 'completed') time += entry.elapsed_ms;
        row.append(name, status);
        $('trace').append(row);
    }
    $('traceStatus').textContent = (time / 1000).toFixed(2) + ' s measured across recorded stages';
    (first || $('trace').querySelector('button'))?.click();
}

function syncTabs() {
    for (const [index, view] of results.entries()) {
        for (const prefix of ['view', 'trace']) {
            const button = $(prefix + index);
            button.textContent = view.data.view_label;
            button.setAttribute('aria-pressed', String(index === active));
        }
    }
    $('viewTabs').hidden = results.length < 2;
    $('traceViewTabs').hidden = results.length < 2;
}

async function showView(index) {
    if (!results[index] || gesture) return;
    const version = ++revision;
    active = index;
    const view = selected();
    syncTabs();
    rendering = true;
    $('findings').replaceChildren();
    $('experimentalPanel').hidden = true;
    $('referencePanel').hidden = true;
    $('warningsPanel').hidden = true;
    $('trace').replaceChildren();
    setTracePreview();
    displayEmpty('Loading selected view…');
    try {
        const [image, mask] = await Promise.all([
            loadImage(pngUrl(view.data.preview_png)),
            view.data.mask_png ? loadImage(pngUrl(view.data.mask_png)) : null
        ]);
        if (version !== revision) return;
        drawImage(image);
        if (mask) drawMask(mask, view);
        drawBoxes(view.data.boxes);
        await renderReference(view, version);
        if (version !== revision) return;
        inputReady = !!view.data.preprocessed_png;
        if (inputReady) modelInput.src = pngUrl(view.data.preprocessed_png);
        applyLayer('overlay');
        showFindings(view.data);
        showTrace(view.data);
        $('editStatus').textContent = view.reviewed ? 'Manual mask edits are stored for this view.' : mask ? 'Use Mask only or turn on the experimental overlay to review V4.' : '';
    } catch (failure) {
        if (version === revision) {
            displayEmpty('This view could not be displayed.');
            error(failure.message);
        }
    } finally {
        if (version === revision) rendering = false;
        updateControls();
    }
}

for (let index = 0; index < 2; index += 1) {
    for (const prefix of ['view', 'trace']) $(prefix + index).onclick = () => { if (!busy) showView(index); };
}

async function fileData(file) {
    if (file.size > 12 * 1024 * 1024) throw new Error('Each image must be 12 MiB or smaller.');
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error('Cannot read the selected file.'));
        reader.onload = () => resolve({ name: file.name, base64: String(reader.result).split(',')[1] });
        reader.readAsDataURL(file);
    });
}

async function runInference() {
    const [primary, second] = activeDemo ? demoFiles : [$('file').files[0], $('second').files[0]];
    if (!primary) {
        $('caseSetup').open = true;
        error('Select a primary radiograph.');
        $('file').focus();
        return;
    }
    if ($('split').checked && second) {
        error('Choose separate files or an equal-half split, not both.');
        return;
    }
    if (busy || gesture) return;
    error();
    busy = true;
    rendering = false;
    clearResults();
    $('run').disabled = true;
    $('run').textContent = 'Running…';
    $('traceStatus').textContent = 'Inference is running. The measured trace will appear when it finishes.';
    syncSetupControls();
    try {
        const payload = {
            image: await fileData(primary), region: $('region').value, segmentation: $('seg').checked,
            anatomy: $('anatomy').checked, pediatric: $('pediatric').checked, confirmed_positive: $('confirmed').checked,
            split_composite: $('split').checked, intermediates: $('intermediates').checked
        };
        if (second) payload.second = await fileData(second);
        const response = await fetch('/analyze', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Inference failed.');
        const secondary = data.second_result;
        delete data.second_result;
        layout = data.source_layout;
        results = [data, ...(secondary ? [secondary] : [])].map((view, index) => ({
            data: activeDemo?.views[index] ? { ...view, view_label: activeDemo.views[index].view_title } : view,
            reference: activeDemo?.views[index], reviewed: null, history: []
        }));
        await showView(0);
        if (imageReady) {
            $('caseSetup').open = false;
            if (mobile.matches && !$('page-case').hidden) $('reviewTitle').scrollIntoView({ block: 'nearest' });
        }
    } catch (failure) {
        error(failure.message);
        $('traceStatus').textContent = 'Inference failed. No trace was returned.';
    } finally {
        busy = false;
        $('run').disabled = false;
        $('run').textContent = 'Run inference';
        syncSetupControls();
        updateControls();
    }
}
$('run').onclick = runInference;

for (const [id, name] of [['pan', 'pan'], ['brush', 'draw'], ['erase', 'erase']]) {
    $(id).onclick = () => { if (!gesture) { tool = name; updateControls(); } };
}

$('boxes').onclick = () => {
    boxesVisible = !boxesVisible;
    $('boxes').setAttribute('aria-pressed', String(boxesVisible));
    applyLayer(layer);
};
$('opacity').oninput = () => applyLayer(layer);

function paint(event, previous) {
    const bounds = stage.getBoundingClientRect();
    const factor = maskCanvas.width / bounds.width;
    const point = { x: (event.clientX - bounds.left) * factor, y: (event.clientY - bounds.top) * factor };
    maskContext.globalCompositeOperation = tool === 'erase' ? 'destination-out' : 'source-over';
    maskContext.strokeStyle = maskContext.fillStyle = '#ff6777';
    maskContext.lineCap = 'round';
    maskContext.lineJoin = 'round';
    const radius = Number($('radius').value) * factor;
    maskContext.lineWidth = radius * 2;
    maskContext.beginPath();
    if (previous) {
        maskContext.moveTo(previous.x, previous.y);
        maskContext.lineTo(point.x, point.y);
        maskContext.stroke();
    } else {
        maskContext.arc(point.x, point.y, radius, 0, Math.PI * 2);
        maskContext.fill();
    }
    maskContext.globalCompositeOperation = 'source-over';
    return point;
}

viewport.onpointerdown = event => {
    if (!imageReady || busy || rendering || gesture || event.button !== 0) return;
    const pan = tool === 'pan' && zoom > 1;
    if (!pan && !(originalMask && tool !== 'pan' && (layer === 'mask' || (layer === 'overlay' && $('v4Overlay').checked)))) return;
    if (!pan) {
        const area = stage.getBoundingClientRect();
        if (event.clientX < area.left || event.clientX >= area.right || event.clientY < area.top || event.clientY >= area.bottom) return;
    }
    viewport.setPointerCapture(event.pointerId);
    gesture = pan
        ? { kind: 'pan', id: event.pointerId, x: event.clientX - offset.x, y: event.clientY - offset.y }
        : { kind: 'edit', id: event.pointerId, last: paint(event), before: selected().reviewed };
    updateControls();
};

viewport.onpointermove = event => {
    if (!gesture || event.pointerId !== gesture.id) return;
    if (gesture.kind === 'pan') {
        offset.x = event.clientX - gesture.x;
        offset.y = event.clientY - gesture.y;
        fitStage();
    } else {
        gesture.last = paint(event, gesture.last);
    }
};

function finishGesture(event) {
    if (!gesture || event.pointerId !== gesture.id) return;
    if (gesture.kind === 'edit') {
        const view = selected();
        const maxUndo = Math.max(1, Math.min(12, Math.floor(64 * 1024 * 1024 / (maskCanvas.width * maskCanvas.height * 4))));
        view.history.push(gesture.before);
        if (view.history.length > maxUndo) view.history.shift();
        view.reviewed = maskContext.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
        $('editStatus').textContent = 'Manual mask edit saved for this view.';
    }
    gesture = null;
    updateControls();
}
viewport.onpointerup = viewport.onpointercancel = viewport.onlostpointercapture = finishGesture;

$('undo').onclick = () => {
    const view = selected();
    if (!view?.history.length || gesture) return;
    view.reviewed = view.history.pop();
    maskContext.putImageData(view.reviewed || originalMask, 0, 0);
    $('editStatus').textContent = 'Last mask edit undone.';
    updateControls();
};

$('reset').onclick = () => {
    const view = selected();
    if (!view?.reviewed || gesture) return;
    view.reviewed = null;
    view.history = [];
    maskContext.putImageData(originalMask, 0, 0);
    $('editStatus').textContent = 'Original predicted mask restored.';
    updateControls();
};

function binaryMask(source) {
    const output = document.createElement('canvas');
    output.width = source.width;
    output.height = source.height;
    const context = output.getContext('2d');
    const pixels = context.createImageData(source.width, source.height);
    for (let index = 0; index < pixels.data.length; index += 4) {
        const value = source.data[index + 3] >= 128 ? 255 : 0;
        pixels.data[index] = pixels.data[index + 1] = pixels.data[index + 2] = value;
        pixels.data[index + 3] = 255;
    }
    context.putImageData(pixels, 0, 0);
    return output.toDataURL('image/png');
}

function download(url, filename) {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
}

$('exportMask').onclick = () => {
    const view = selected();
    if (!view || !originalMask || gesture) return;
    const url = view.reviewed ? binaryMask(view.reviewed) : pngUrl(view.data.mask_png);
    download(url, 'fractureiq_view_' + (active + 1) + '_reviewed_mask.png');
};

$('exportJson').onclick = () => {
    if (!results.length || gesture) return;
    const views = results.map(({ data, reviewed, reference }) => {
        const { preview_png, preprocessed_png, pipeline, ...output } = data;
        output.pipeline = pipeline.map(({ preview_png: image, ...entry }) => entry);
        output.manual_review = {
            edited: !!reviewed, verified: false,
            mask_png: reviewed ? binaryMask(reviewed).split(',')[1] : data.mask_png || null
        };
        if (reference) output.publisher_reference = {
            label: reference.label, boxes: reference.boxes, mask_available: !!reference.reference_mask,
            source: activeDemo.dataset, source_url: activeDemo.source_url, paired_subtype: activeDemo.paired_subtype
        };
        return output;
    });
    const url = URL.createObjectURL(new Blob([JSON.stringify({ source_layout: layout, clinical_release: false, views }, null, 2)], { type: 'application/json' }));
    download(url, 'fractureiq_research_result.json');
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};

fetch('/health').then(response => {
    if (!response.ok) throw new Error('Offline');
    return response.json();
}).then(data => {
    $('status').textContent = data.device.toUpperCase() + ' · ' + data.models + ' models';
}).catch(() => { $('status').textContent = 'Backend offline'; });
updateOptions();
updateControls();
