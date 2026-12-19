"""Run local regression and profiling checks without exporting radiograph pixels."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import statistics
import struct
import subprocess
import threading
from time import perf_counter
import urllib.error
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch

from fractureiq.app import analyze_request, read_image
from fractureiq.inference import Engine, ROOT, digest


def pack(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return {'name': 'fixture.png', 'base64': base64.b64encode(stream.getvalue()).decode()}


def unpack(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        return np.asarray(image).copy()


def synthetic(width, height):
    image = Image.new('L', (width, height), 30)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((width//3, 10, width//2, height-10), 7, fill=175)
    draw.line((width//3, height//2, width//2, height//2+8), fill=85, width=3)
    return image


def memory_mib():
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ('peak_working', 'working', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    process = ctypes.windll.kernel32.GetCurrentProcess()
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    if not get_memory(process, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return {'working_set': round(counters.working / 2**20, 2), 'peak_working_set': round(counters.peak_working / 2**20, 2)}


def timed(engine, study, repeats=3):
    durations = []
    peaks = []
    reserved = []
    result = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = analyze_request(engine, study)
        torch.cuda.synchronize()
        durations.append(round((perf_counter() - start) * 1000, 2))
        peaks.append(round(torch.cuda.max_memory_allocated() / 2**20, 2))
        reserved.append(round(torch.cuda.max_memory_reserved() / 2**20, 2))
    return result, {
        'elapsed_ms': durations,
        'median_ms': statistics.median(durations),
        'peak_allocated_mib': peaks,
        'peak_reserved_mib': reserved,
        'rss_after_mib': memory_mib(),
    }


def overlap(prediction, reference):
    prediction = prediction > 0
    reference = reference > 0
    shared = int(np.count_nonzero(prediction & reference))
    proposed = int(np.count_nonzero(prediction))
    target = int(np.count_nonzero(reference))
    return {
        'dice': 2 * shared / max(1, proposed + target),
        'iou': shared / max(1, proposed + target - shared),
        'foreground_pixels': proposed, 'reference_pixels': target, 'intersection_pixels': shared,
    }


def development_probe(engine, research):
    cohort = research / 'fracatlas_audit/seg_cohort'
    rows = [json.loads(line) for line in (cohort/'manifest.jsonl').read_text().splitlines()]
    seen = {}
    duplicates = Counter()
    counts = Counter()
    chosen = []
    with zipfile.ZipFile(research/'fracatlas_audit/FracAtlas.zip') as archive:
        for row in rows:
            name = 'FracAtlas/images/Fractured/' + row['source_image']
            image = read_image(archive.read(name), name)
            marker = hashlib.sha256(struct.pack('II', *image.size) + image.tobytes()).digest()
            split = row['split']
            prior = seen.setdefault(marker, set())
            if prior:
                duplicates['cross_split' if prior - {split} else 'within_split'] += 1
            prior.add(split)
            counts[split] += 1
            if split == 'val' and len(chosen) < 2:
                mask_path = Path(row['mask'])
                if not mask_path.is_absolute():
                    mask_path = cohort / mask_path
                with Image.open(mask_path) as mask:
                    chosen.append((image, mask.convert('L')))

    first, truth = chosen[0]
    second, _ = chosen[1]
    # The first source is kept intact. A same-size second panel makes midpoint cropping exact.
    second = second.resize(first.size, Image.Resampling.LANCZOS)
    composite = Image.new('L', (first.width * 2, first.height))
    composite.paste(first, (0, 0))
    composite.paste(second, (first.width, 0))
    opts = dict(region='wrist', pediatric=False, segmentation=True)
    singles = analyze_request(engine, dict(image=pack(first), second=pack(second), **opts))
    explicit = analyze_request(engine, dict(image=pack(composite), split_composite=True, **opts))
    combined = analyze_request(engine, dict(image=pack(composite), **opts))
    masks = [unpack(d['mask_png']) for d in (singles, singles['second_result'], explicit, explicit['second_result'], combined)]
    assert np.array_equal(masks[0], masks[2]) and np.array_equal(masks[1], masks[3])
    assert masks[0].shape == (first.height, first.width)
    assert masks[4].shape == (first.height, first.width * 2)
    explicit_geometry = {
        'same_primary_mask': True, 'same_secondary_mask': True,
        'matching_shapes': True, 'construction': 'Two unrelated existing development panels. The right panel was resized to the left panel before composing.',
        'joint_left_comparison': overlap(masks[4][:, :first.width], masks[0]),
        'joint_right_comparison': overlap(masks[4][:, first.width:], masks[1]),
    }
    return {
        'decoded_cohort_counts': dict(counts), 'decoded_cross_split_exact_duplicates': duplicates['cross_split'],
        'decoded_within_split_exact_duplicates': duplicates['within_split'], 'patient_ids_in_manifest': False,
        'split_geometry': explicit_geometry,
        'first_development_panel_with_publisher_mask': overlap(masks[0], np.asarray(truth.resize(first.size, Image.Resampling.NEAREST))),
    }


def http_probe(base, research_payload):
    def request(path, payload=None, headers=None):
        body = None if payload is None else json.dumps(payload).encode()
        fields = {'Content-Type': 'application/json', **(headers or {})}
        req = urllib.request.Request(base + path, data=body, headers=fields)
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    good = {'region': 'wrist', 'image': pack(synthetic(192, 256))}
    broken = {'name': 'invalid.dcm', 'base64': base64.b64encode(b'invalid image').decode()}
    checks = {
        'root': request('/')[0], 'script': request('/app.js')[0], 'css': request('/styles.css')[0],
        'favicon': request('/favicon.png')[0], 'health': request('/health')[0],
        'unknown': request('/unavailable')[0],
        'broken_dicom': request('/analyze', dict(good, image=broken))[0],
        'empty_second': request('/analyze', dict(good, second={}))[0],
        'unsupported_type': request('/analyze', good, {'Content-Type': 'text/plain'})[0],
        'foreign_origin': request('/analyze', good, {'Origin': 'https://example.invalid'})[0],
        'valid_scope_skip': request('/analyze', good)[0],
    }
    assert checks == dict(root=200, script=200, css=200, favicon=200, health=200, unknown=404, broken_dicom=400,
                          empty_second=400, unsupported_type=415, foreign_origin=403, valid_scope_skip=200), checks
    barrier = threading.Barrier(2)
    def parallel(_):
        barrier.wait(timeout=5)
        return request('/analyze', research_payload)[0]
    with ThreadPoolExecutor(2) as pool:
        checks['simultaneous_analyses'] = sorted(pool.map(parallel, (1, 2)))
    assert checks['simultaneous_analyses'] == [200, 503]
    checks['recovery'] = request('/analyze', good)[0]
    checks['no_store'] = request('/')[1]['Cache-Control']
    assert checks['recovery'] == 200 and checks['no_store'] == 'no-store'
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    options = parser.parse_args()
    torch.set_num_threads(3)
    engine = Engine(device='cuda')
    initial = memory_mib()
    all_assets = engine.spec['models'].values()
    assert all(digest(ROOT/asset['file']) == asset['sha256'] for asset in all_assets)
    anatomy = engine.spec['flexray']
    assert digest(ROOT/anatomy['local_relative_path']) == anatomy['sha256']
    left = pack(synthetic(384, 512))
    right = pack(synthetic(320, 480))
    wrist = dict(image=left, region='wrist', pediatric=True, segmentation=True, intermediates=True)
    isolated, wrist_time = timed(engine, wrist)
    _, paired_time = timed(engine, dict(wrist, second=right))
    _, anatomy_time = timed(engine, dict(wrist, anatomy=True), repeats=2)
    names = [entry['stage'] for entry in isolated['pipeline']]
    assert names.index('Coordinate restoration') < names.index('Mask threshold')
    assert all('elapsed_ms' in stage and stage['elapsed_ms'] >= 0 for stage in isolated['pipeline'] if stage['status']=='completed')
    for stage in isolated['pipeline']:
        if 'preview_png' in stage:
            assert max(unpack(stage['preview_png']).shape[:2]) <= 384
    report = {
        'gpu': torch.cuda.get_device_name(),
        'torch': torch.__version__,
        'driver_query': subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version,memory.total,memory.used',
                                                 '--format=csv,noheader'], text=True).strip(),
        'protocol': 'Local process, wall clock with CUDA synchronization; includes image decode, model load, inference and PNG serialization. Synthetic inputs except for development geometry and duplicate audit.',
        'initial_rss_mib': initial, 'single_with_v4': wrist_time, 'paired_with_v4': paired_time,
        'single_v4_and_flexray': anatomy_time, 'stages': names, 'asset_hashes_verified': 10,
    }
    report['development'] = development_probe(engine, options.research)
    report['http'] = http_probe(options.url, wrist)
    options.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
