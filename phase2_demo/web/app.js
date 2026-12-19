(() => {
    'use strict';

    const integrated = document.getElementById('page-geometry');
    const $ = id => document.getElementById(integrated ? 'geo-' + id : id);
    const G = Geometry;
    const canvas = $('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const maskOptions = $('anatomy');
    let image = null;
    let gray = null;
    let mask = null;
    let maskSource = null;
    let boundary = null;
    let boundaryOverlay = null;
    let support = null;
    let axes = { A:null, B:null };
    let history = [];
    let action = null;
    let pending = null;
    let layer = 'original';
    let generation = 0;
    let maskRevision = 0;
    let source = null;
    let elapsed = null;
    let anatomicalMasks = {};
    let decoding = false;
    const viewport = $('viewport');
    let zoom = 1;
    let offset = {x:0,y:0};
    let panMode = false;
    let drag = null;
    let anatomyDisplay = null;

    function placeCanvas() {
        if (!viewport || !image || !viewport.clientWidth) return;
        const fit = Math.min(viewport.clientWidth / canvas.width, viewport.clientHeight / canvas.height);
        const width = canvas.width * fit * zoom;
        const height = canvas.height * fit * zoom;
        const clamp = (v, bound) => Math.max(-bound, Math.min(bound, v));
        offset.x = clamp(offset.x, Math.max(0, (width - viewport.clientWidth) / 2));
        offset.y = clamp(offset.y, Math.max(0, (height - viewport.clientHeight) / 2));
        canvas.style.width = width + 'px';
        canvas.style.height = height + 'px';
        canvas.style.transform = 'translate(calc(-50% + ' + offset.x + 'px), calc(-50% + ' + offset.y + 'px))';
    }

    function resetViewport() {
        zoom = 1;
        offset = {x:0,y:0};
        panMode = false;
        drag = null;
        placeCanvas();
    }

    function setZoom(value) {
        zoom = Math.min(8, Math.max(1, value));
        if (zoom === 1) resetViewport();
        placeCanvas();
        updateAvailability();
    }

    if (viewport) {
        new ResizeObserver(placeCanvas).observe(viewport);
        $('zoomOut').onclick = () => setZoom(zoom / 1.5);
        $('zoomIn').onclick = () => setZoom(zoom * 1.5);
        $('fit').onclick = () => setZoom(1);
        $('pan').onclick = () => {
            panMode = !panMode;
            if (panMode) cancelSelection();
            update();
        };
        viewport.addEventListener('pointerdown', event => {
            if (!panMode || event.target.closest('button') || event.button !== 0 || drag) return;
            drag = {id:event.pointerId, x:event.clientX-offset.x, y:event.clientY-offset.y};
            viewport.setPointerCapture(event.pointerId);
            updateAvailability();
        });
        viewport.addEventListener('pointermove', event => {
            if (event.pointerId !== drag?.id) return;
            offset = {x:event.clientX-drag.x,y:event.clientY-drag.y};
            placeCanvas();
        });
        for (const type of ['pointerup','pointercancel','lostpointercapture']) {
            viewport.addEventListener(type, event => {
                if (event.pointerId !== drag?.id) return;
                drag = null;
                updateAvailability();
            });
        }
    }

    function error(value = '') {
        $('error').textContent = value instanceof Error ? value.message : value;
    }

    function message(value) {
        $('instruction').textContent = value;
    }

    function cancelSelection() {
        action = null;
        pending = null;
    }

    function resetAxes() {
        axes = { A:null, B:null };
        history = [];
        cancelSelection();
        $('verified').checked = false;
    }

    function updateAvailability() {
        const available = !!image && !decoding;
        for (const id of ['maskFile','method','compute','original','overlay','manualA','manualB','clear','json','png']) {
            $(id).disabled = !available;
        }
        $('q').disabled = !available || $('method').value === 'mask';
        $('edgeOnly').disabled = !available || !boundary;
        $('opacity').disabled = !available || !boundary || layer === 'original';
        for (const id of ['roiA','roiB']) $(id).disabled = !available || !support;
        $('undo').disabled = !available || !history.length;
        $('verified').disabled = !available || !(axes.A && axes.B) || !!action;
        if (maskOptions) maskOptions.disabled = !available || !Object.keys(anatomicalMasks).length;
        if (viewport) {
            $('zoomOut').disabled = $('fit').disabled = !available || zoom === 1;
            $('zoomIn').disabled = !available || zoom === 8;
            $('pan').disabled = !available || zoom === 1;
            $('pan').setAttribute('aria-pressed',String(panMode));
            if (panMode) viewport.dataset.pan = drag ? 'active' : 'ready';
            else delete viewport.dataset.pan;
            $('showEdges').disabled = !available || !boundary;
            $('showAnatomy').disabled = !available || !mask;
            $('showRois').disabled = !available || !(axes.A?.roi || axes.B?.roi);
            $('showAxes').disabled = $('showLandmarks').disabled = !available || !(axes.A || axes.B);
        }
    }

    function initialize(data, width, height, info, anatomy = {}) {
        canvas.width = width;
        canvas.height = height;
        image = data;
        gray = new Uint8Array(width * height);
        for (let i = 0; i < gray.length; i++) {
            gray[i] = Math.round(.299 * data.data[4*i] + .587 * data.data[4*i+1] + .114 * data.data[4*i+2]);
        }
        source = info;
        anatomicalMasks = anatomy;
        maskRevision++;
        mask = maskSource = boundary = boundaryOverlay = support = elapsed = null;
        anatomyDisplay = null;
        resetAxes();
        $('maskFile').value = '';
        $('method').value = 'edges';
        $('method').options[1].disabled = true;
        if (maskOptions) {
            maskOptions.replaceChildren(new Option('Select an anatomical label', ''));
            for (const label of Object.keys(anatomy)) {
                maskOptions.add(new Option(label + ' · experimental', label));
            }
            $('anatomyField').hidden = !Object.keys(anatomy).length;
        }
        $('source').textContent = info.label;
        const [sourceWidth, sourceHeight] = info.source_dimensions_px;
        $('dims').textContent = width + ' × ' + height + ' px' +
            (sourceWidth === width && sourceHeight === height ? '' : ' · resampled for review');
        $('empty').hidden = true;
        canvas.hidden = false;
        layer = 'original';
        error();
        message('Extract boundaries for PCA, or select two landmarks per axis.');
        if (integrated) {
            $('setup').open = false;
            $('showAnatomy').checked = false;
            for (const id of ['showEdges','showRois','showAxes','showLandmarks']) $(id).checked = true;
        }
        resetViewport();
        update();
    }

    function clearInput() {
        generation++;
        maskRevision++;
        image = gray = mask = maskSource = boundary = boundaryOverlay = support = elapsed = source = null;
        anatomicalMasks = {};
        anatomyDisplay = null;
        decoding = false;
        resetAxes();
        canvas.width = canvas.height = 1;
        canvas.hidden = true;
        $('empty').hidden = false;
        $('source').textContent = 'No image loaded.';
        $('dims').textContent = '—';
        $('file').value = '';
        $('maskFile').value = '';
        if (maskOptions) $('anatomyField').hidden = true;
        error();
        message('Ready for an image.');
        if (integrated) $('setup').open = true;
        resetViewport();
        update();
    }

    async function rasterFromUrl(url, { resize = false, dimensions = null, smooth = true } = {}) {
        const img = new Image();
        img.src = url;
        try {
            await img.decode();
        } catch {
            throw new Error('Image could not be decoded.');
        }
        const original = [img.naturalWidth, img.naturalHeight];
        if (Math.min(...original) < 3) throw new Error('Image requires at least 3 pixels on each side.');
        if (dimensions && original.some((value, i) => value !== dimensions[i])) {
            throw new Error('Mask dimensions must exactly match the current image.');
        }
        const pixelCount = original[0] * original[1];
        if (!resize && pixelCount > G.MAX_PIXELS) throw new Error('Local rasters are limited to 4 million pixels. Use the workbench for larger images.');
        const scale = Math.min(1, Math.sqrt(G.MAX_PIXELS / pixelCount));
        const [width,height] = original.map(value => Math.floor(value * scale));
        if (Math.min(width,height) < 3) throw new Error('Image is too narrow to resample safely.');
        const temp = document.createElement('canvas');
        temp.width = width;
        temp.height = height;
        const context = temp.getContext('2d', { willReadFrequently: true });
        context.imageSmoothingEnabled = smooth;
        context.drawImage(img, 0, 0, width, height);
        const data = context.getImageData(0, 0, width, height);
        for (let i = 3; i < data.data.length; i += 4) {
            if (data.data[i] !== 255) throw new Error('Use an opaque raster.');
        }
        return { data, width, height, original };
    }

    async function localRaster(file, restrictToPng = false) {
        const allowed = restrictToPng ? ['image/png'] : ['image/png','image/jpeg','image/bmp','image/x-ms-bmp'];
        if (!file || file.size > 12*1024*1024 || !allowed.includes(file.type)) {
            throw new Error(restrictToPng ? 'Choose a binary PNG up to 12 MiB.' : 'Choose a PNG, JPEG or BMP up to 12 MiB.');
        }
        const url = URL.createObjectURL(file);
        try {
            return await rasterFromUrl(url);
        } finally {
            URL.revokeObjectURL(url);
        }
    }

    async function loadInput(reader, info, anatomy) {
        const version = ++generation;
        ++maskRevision;
        decoding = true;
        error();
        message('Loading image…');
        updateAvailability();
        try {
            const raster = await reader();
            if (version !== generation) return;
            initialize(raster.data, raster.width, raster.height, { ...info, source_dimensions_px:raster.original }, anatomy);
        } catch (failure) {
            if (version === generation) {
                error(failure);
                message(image ? 'Previous image retained.' : 'Image unavailable.');
            }
        } finally {
            if (version === generation) {
                decoding = false;
                update();
            }
        }
    }

    $('file').onchange = () => {
        const file = $('file').files[0];
        if (file) loadInput(() => localRaster(file), { type:'user_raster', label:'Local raster · ' + file.name });
    };

    $('fixture').onclick = () => {
        const fixture = G.fixture();
        const data = new ImageData(fixture.w, fixture.h);
        for (let i = 0; i < fixture.gray.length; i++) {
            data.data[4*i] = data.data[4*i+1] = data.data[4*i+2] = fixture.gray[i];
            data.data[4*i+3] = 255;
        }
        generation++;
        decoding = false;
        $('file').value = '';
        initialize(data, fixture.w, fixture.h, {
            type:'synthetic_fixture', label:'Synthetic geometry fixture', reference_angle_deg:fixture.expected,
            source_dimensions_px:[fixture.w, fixture.h]
        });
        mask = fixture.binary;
        maskSource = 'Synthetic fixture anatomy';
        $('method').options[1].disabled = false;
        message('Known synthetic geometry. Its binary mask is available for the boundary method.');
        update();
    };

    if (integrated) {
        window.addEventListener('fractureiq:geometry-open', ({detail}) => {
            // Release the previous case even if the new image cannot be decoded.
            clearInput();
            loadInput(() => rasterFromUrl(detail.url,{resize:true}), detail.source, detail.anatomy);
        });
        window.addEventListener('fractureiq:geometry-clear', () => {
            if (source?.type === 'workbench_view' || decoding) clearInput();
        });
    }

    function binaryMask(raster) {
        const {data,width,height} = raster;
        const binary = new Uint8Array(width*height);
        let count = 0;
        for (let i = 0; i < binary.length; i++) {
            const p = 4*i;
            const value = data.data[p];
            if (value !== data.data[p+1] || value !== data.data[p+2] || (value !== 0 && value !== 255)) {
                throw new Error('Mask must contain only black and white pixels.');
            }
            binary[i] = value === 255 ? 1 : 0;
            count += binary[i];
        }
        if (count < 20 || count === binary.length) throw new Error('Mask requires both background and supported foreground.');
        return binary;
    }

    async function loadMask(reader, label) {
        if (!image || decoding) return;
        const version = generation;
        const token = ++maskRevision;
        error();
        try {
            const raster = await reader();
            if (version !== generation || token !== maskRevision) return;
            if (raster.width !== canvas.width || raster.height !== canvas.height) {
                throw new Error('Mask dimensions must exactly match the current image.');
            }
            mask = binaryMask(raster);
            maskSource = label;
            anatomyDisplay = null;
            if (integrated) $('showAnatomy').checked = true;
            $('method').options[1].disabled = false;
            $('method').value = 'mask';
            compute();
            if (integrated) $('setup').open = false;
        } catch (failure) {
            if (version !== generation || token !== maskRevision) return;
            error(failure);
            $('maskFile').value = '';
            if (maskOptions) maskOptions.value = '';
        }
    }

    $('maskFile').onchange = () => {
        const file = $('maskFile').files[0];
        if (!file) return;
        if (maskOptions) maskOptions.value = '';
        loadMask(() => localRaster(file, true), 'User-supplied binary mask · ' + file.name);
    };

    if (maskOptions) maskOptions.onchange = () => {
        const label = maskOptions.value;
        if (!label) {
            ++maskRevision;
            return;
        }
        $('maskFile').value = '';
        loadMask(() => rasterFromUrl('data:image/png;base64,' + anatomicalMasks[label], {
            dimensions:source.source_dimensions_px, resize:true, smooth:false
        }), 'Experimental FleXray anatomy · ' + label);
    };

    function invalidateBoundary() {
        boundary = boundaryOverlay = support = elapsed = null;
        resetAxes();
        layer = 'original';
        update();
    }

    $('method').onchange = invalidateBoundary;
    $('q').oninput = () => {
        $('qValue').textContent = $('q').value + '%';
        invalidateBoundary();
    };

    function compute() {
        if (!image || decoding) return;
        try {
            error();
            resetAxes();
            const start = performance.now();
            if ($('method').value === 'mask') {
                if (!mask) throw new Error('Load a binary anatomy mask.');
                boundary = G.maskBoundary(mask, canvas.width, canvas.height);
                support = mask;
            } else {
                boundary = G.edges(gray, canvas.width, canvas.height, Number($('q').value)/100);
                support = boundary.binary;
            }
            elapsed = performance.now() - start;
            boundaryOverlay = colorLayer(boundary.binary, [90,225,241]);
            layer = 'overlay';
            message(boundary.kept ? 'Use Fit ROI A or B, then select opposite corners of a shaft region.' : 'No boundary candidates. Try manual landmarks or another image.');
            update();
        } catch (failure) {
            error(failure);
        }
    }

    $('compute').onclick = compute;
    for (const id of ['original','overlay','edgeOnly']) $(id).onclick = () => {
        layer = id;
        update();
    };
    $('opacity').oninput = draw;
    if (integrated) {
        for (const id of ['showEdges','showAnatomy','showRois','showAxes','showLandmarks']) $(id).onchange = draw;
    }

    function colorLayer(binary, color) {
        const pixels = new ImageData(canvas.width, canvas.height);
        for (let i = 0; i < binary.length; i++) {
            if (!binary[i]) continue;
            const p = 4*i;
            pixels.data[p] = color[0];
            pixels.data[p+1] = color[1];
            pixels.data[p+2] = color[2];
            pixels.data[p+3] = 255;
        }
        const overlay = document.createElement('canvas');
        overlay.width = canvas.width;
        overlay.height = canvas.height;
        overlay.getContext('2d').putImageData(pixels,0,0);
        return overlay;
    }

    function start(which, kind) {
        if (!image || decoding || (kind === 'roi' && !support)) return;
        error();
        panMode = false;
        cancelSelection();
        action = { which, kind };
        if (layer === 'original') layer = 'overlay';
        message(kind === 'roi' ? 'Axis ' + which + ': select the first corner of the shaft ROI.' : 'Axis ' + which + ': select the first shaft landmark.');
        update();
    }

    for (const which of ['A','B']) {
        $('roi'+which).onclick = () => start(which,'roi');
        $('manual'+which).onclick = () => start(which,'manual');
    }

    function coordinate(event) {
        const bounds = canvas.getBoundingClientRect();
        return [
            Math.max(0,Math.min(canvas.width-1,(event.clientX-bounds.left)*canvas.width/bounds.width)),
            Math.max(0,Math.min(canvas.height-1,(event.clientY-bounds.top)*canvas.height/bounds.height))
        ];
    }

    canvas.onclick = event => {
        if (!action || decoding || panMode) return;
        const point = coordinate(event);
        if (!pending) {
            pending = point;
            message(action.kind === 'roi' ? 'Select the opposite ROI corner.' : 'Select the second landmark.');
            draw();
            return;
        }
        try {
            let axis;
            if (action.kind === 'roi') {
                const region = G.roi(canvas.width,canvas.height,pending,point);
                axis = G.fitAxis(support,canvas.width,canvas.height,region);
                // Apply the same minimum axis span used by the angle function.
                G.line(...axis.points);
                axis.method = $('method').value === 'mask' ? 'PCA · anatomy-mask pixels' : 'PCA · intensity candidates';
            } else {
                axis = { ...G.line(pending,point), method:'Manual landmarks' };
            }
            history.push({...axes});
            axes[action.which] = axis;
            $('verified').checked = false;
            cancelSelection();
            error();
            message('Axis stored. Inspect both axes before confirming review.');
            update();
        } catch (failure) {
            error(integrated && action.kind === 'roi' ?
                failure.message + ' Try a tighter shaft ROI or place two manual landmarks.' : failure);
            pending = null;
            message('Select the first point again.');
            draw();
        }
    };

    canvas.onkeydown = event => {
        if (event.key === 'Escape') {
            cancelSelection();
            message('Selection cancelled.');
            update();
        }
    };

    $('undo').onclick = () => {
        if (!history.length) return;
        axes = history.pop();
        $('verified').checked = false;
        cancelSelection();
        error();
        message('Previous axes restored. Review confirmation cleared.');
        update();
    };
    $('clear').onclick = () => {
        resetAxes();
        error();
        message('Axes cleared.');
        update();
    };
    $('verified').onchange = update;

    function paintedAxis(axis, color) {
        const scale = Math.max(1, canvas.width/440);
        ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = 2*scale;
        if (axis.roi && (!integrated || $('showRois').checked)) {
            const {x0,y0,x1,y1} = axis.roi;
            if (integrated) ctx.strokeStyle = '#a2b3c5';
            ctx.setLineDash([5*scale,4*scale]);
            ctx.strokeRect(x0,y0,x1-x0,y1-y0);
            ctx.setLineDash([]);
            ctx.strokeStyle = color;
        }
        if (!integrated || $('showAxes').checked) {
            ctx.beginPath();
            ctx.moveTo(...axis.points[0]);
            ctx.lineTo(...axis.points[1]);
            ctx.stroke();
        }
        if (!integrated || $('showLandmarks').checked) {
            if (integrated) ctx.fillStyle = '#f1f6fb';
            for (const point of axis.points) {
                ctx.beginPath();
                ctx.arc(...point,3*scale,0,Math.PI*2);
                ctx.fill();
            }
        }
    }

    function draw() {
        if (!image) return;
        if (layer === 'edgeOnly') {
            ctx.fillStyle = '#070d10';
            ctx.fillRect(0,0,canvas.width,canvas.height);
        } else {
            ctx.putImageData(image,0,0);
        }
        if (layer === 'original') return;
        if (integrated && mask && $('showAnatomy').checked) {
            anatomyDisplay ||= colorLayer(mask,[195,167,255]);
            ctx.globalAlpha = Number($('opacity').value)/280;
            ctx.drawImage(anatomyDisplay,0,0);
            ctx.globalAlpha = 1;
        }
        if (boundaryOverlay && (!integrated || $('showEdges').checked)) {
            ctx.globalAlpha = Number($('opacity').value)/100;
            ctx.drawImage(boundaryOverlay,0,0);
            ctx.globalAlpha = 1;
        }
        if (axes.A) paintedAxis(axes.A,'#55e6ce');
        if (axes.B) paintedAxis(axes.B,'#ffc779');
        if (pending) {
            ctx.fillStyle = '#fff';
            ctx.beginPath();
            ctx.arc(...pending, Math.max(3,canvas.width/180),0,Math.PI*2);
            ctx.fill();
        }
    }

    function sourcePoints(axis) {
        const [width,height] = source.source_dimensions_px;
        return axis.points.map(([x,y]) => [x*width/canvas.width,y*height/canvas.height]);
    }

    function reviewedAngle() {
        if (!axes.A || !axes.B || action || !$('verified').checked) return null;
        return G.angle(sourcePoints(axes.A),sourcePoints(axes.B));
    }

    function update() {
        updateAvailability();
        for (const id of ['original','overlay','edgeOnly']) {
            $(id).classList.toggle('active',id === layer);
            $(id).setAttribute('aria-pressed',String(id === layer));
        }
        for (const [which,id] of [['A','a'],['B','b']]) {
            const axis = axes[which];
            $(id+'State').textContent = axis?.method || 'Not set';
            $(id+'Detail').textContent = axis?.roi ? axis.support_pixels + ' px · eigenvalue ratio ' + axis.eigenvalue_ratio.toFixed(2) :
                axis ? axis.length_px.toFixed(1) + ' px between landmarks' : 'Select an ROI or two landmarks.';
        }
        const angle = reviewedAngle();
        $('angle').textContent = angle === null ? '—' : angle.toFixed(2) + '°';
        $('angleState').textContent = angle === null ? 'Two reviewed axes required' : 'Reviewed acute 2D axis difference';
        $('edgeCount').textContent = boundary ? boundary.kept.toLocaleString() + ' px' : '—';
        $('edgeDetail').textContent = boundary ? ('threshold' in boundary ? 'Sobel threshold ' + (boundary.threshold ?? 'none') :
            maskSource) + ' · ' + elapsed.toFixed(1) + ' ms' : 'No boundary computation yet';
        if (integrated) {
            $('viewIdentity').textContent = source ? (source.type === 'workbench_view' ? 'Transferred · ' : '') + source.label : 'No image loaded.';
            $('maskProvenance').textContent = maskSource || 'Anatomical mask not loaded';
            $('mobileAngle').hidden = angle === null;
            $('mobileAngle').textContent = angle === null ? '' : angle.toFixed(2) + '°';
            const complete = [Boolean(boundary || axes.A || axes.B),!!axes.A,!!axes.B,angle !== null,angle !== null];
            const firstIncomplete = complete.indexOf(false);
            for (const [index, step] of [...$('progress').children].entries()) {
                step.dataset.complete = String(complete[index]);
                if (index === (firstIncomplete === -1 ? 4 : firstIncomplete)) step.setAttribute('aria-current','step');
                else step.removeAttribute('aria-current');
            }
        }
        draw();
    }

    function save(blob, name) {
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = name;
        anchor.click();
        setTimeout(() => URL.revokeObjectURL(url),1000);
    }

    $('json').onclick = () => {
        if (!image || decoding) return;
        const angle = reviewedAngle();
        const placed = Object.fromEntries(Object.entries(axes).map(([name,axis]) => [name,axis ?
            { ...axis, points_source_px:sourcePoints(axis) } : null]));
        const result = {
            version:G.VERSION, source, dimensions_px:[canvas.width,canvas.height], axes:placed,
            boundary:boundary ? { method:$('method').value, mask_source:$('method').value === 'mask' ? maskSource : null,
                edge_percentile:$('method').value === 'edges' ? Number($('q').value)/100 : null,
                threshold:boundary.threshold ?? null, foreground_pixels:boundary.kept, elapsed_ms:elapsed } : null,
            reviewed:angle !== null, projected_acute_angle_deg:angle, clinical_release:false,
            limitations:'Operator-selected 2D projection. No physical calibration or clinical interpretation.'
        };
        save(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}),'fractureiq_geometry.json');
    };

    $('png').onclick = () => {
        if (image && !decoding) canvas.toBlob(blob => { if (blob) save(blob,'fractureiq_geometry_overlay.png'); },'image/png');
    };

    update();
})();
