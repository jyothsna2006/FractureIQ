"""V4 frozen stage ablations, matched fitting, and calibration/review diagnostics."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from fractureiq.data import transform
from fractureiq.inference import Engine, digest
from fractureiq import v4


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def reference_geometry(image):
    w, h = image.size
    scale = 512 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return (512 - nw) // 2, (512 - nh) // 2, nw, nh


def on_reference(probability, geometry, destination):
    x, y, w, h, *_ = geometry
    a, b, nw, nh = destination
    image = F.interpolate(probability[None, None, y:y+h, x:x+w], size=(nh, nw), mode='bilinear', align_corners=False)[0, 0]
    result = np.zeros((512, 512), dtype=np.float32)
    result[b:b+nh, a:a+nw] = image.numpy()
    return result


def prepare_hash(image):
    small = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    hashes = []
    for view in (small, small[:, ::-1], -small, -small[:, ::-1]):
        nums = np.packbits((view[:, 1:] > view[:, :-1]).ravel())
        hashes.append(int.from_bytes(nums.tobytes(), 'big'))
    content = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    return content, hashes


def near(a, b):
    return a[0] == b[0] or min((a[1][0] ^ other).bit_count() for other in b[1]) <= 3


class Instrumented:
    def __init__(self, engine):
        self.engine = engine
        self.features = None
        self.register = engine.load('v4_global').encoder.register_forward_hook(self.feature_hook)
        for model in ('v4_proposal_detector', 'v4_tile', 'v4_roi'):
            engine.load(model)
        self.tiles = [(a, b) for a in range(0, 385, 192) for b in range(0, 385, 192)]
        window = torch.hann_window(384, periodic=False).clamp_min(.1)
        self.window = window[:, None] * window[None, :]

    def feature_hook(self, module, args, output):
        self.features = output.last_hidden_state.float().mean(dim=(-2, -1))[0].cpu().numpy()

    @torch.inference_mode()
    def run(self, image, roi_thresholds):
        width, height = image.size
        scale = 1536 / max(width, height)
        nw, nh = max(1, round(width*scale)), max(1, round(height*scale))
        canvas = Image.new('L', (1536, 1536))
        canvas.paste(image.resize((nw, nh), Image.Resampling.LANCZOS), ((1536-nw)//2, (1536-nh)//2))
        staged = image.copy()
        staged.thumbnail((768, 768), Image.Resampling.LANCZOS)
        x, geometry = transform(staged, 768)
        net = self.engine.models
        device = self.engine.device
        times = {}
        start = perf_counter()
        output = net['v4_proposal_detector'](v4.norm(canvas, 512)[None].to(device))
        boxes = output['boxes'][0].float().cpu().numpy()
        scores = output['obj'][0].float().sigmoid().cpu().numpy()
        proposals = []
        for j in np.argsort(-scores):
            box = np.clip(boxes[j], 0, 1).tolist()
            if box[2]-box[0] < .005 or box[3]-box[1] < .005:
                continue
            if proposals and scores[j] < .1:
                continue
            if any(v4.overlap(box, prev[0]) > .4 for prev in proposals):
                continue
            proposals.append((box, float(scores[j])))
            if len(proposals) == 3:
                break
        times['proposal_ms'] = (perf_counter()-start)*1000
        start = perf_counter()
        global_input = F.interpolate(x[None], size=(512, 512), mode='bilinear', align_corners=False)
        global_map = F.interpolate(v4.segforward(net['v4_global'], global_input.to(device)).sigmoid()[:, None],
                                   size=(768, 768), mode='bilinear', align_corners=False)[0, 0].cpu()
        features = self.features.copy()
        times['global_ms'] = (perf_counter()-start)*1000
        start = perf_counter()
        inputs = torch.stack([x[:, a:a+384, b:b+384] for a, b in self.tiles])
        predicted = torch.cat([v4.segforward(net['v4_tile'], chunk.to(device)).sigmoid().cpu() for chunk in inputs.split(2)])
        numerator, denominator = torch.zeros(768, 768), torch.zeros(768, 768)
        for (a, b), patch in zip(self.tiles, predicted):
            numerator[a:a+384,b:b+384] += patch * self.window
            denominator[a:a+384,b:b+384] += self.window
        tiled = numerator / denominator.clamp_min(1e-6)
        base = (global_map + tiled) * .5
        times['tiled_ms'] = (perf_counter()-start)*1000
        start = perf_counter()
        rectangles = [v4.region(box) for box, score in proposals]
        stored_crops = []
        if rectangles:
            inputs = torch.stack([v4.norm(canvas.crop(rect), 512) for rect in rectangles])
            predicted = torch.cat([net['v4_roi'](chunk.to(device)).sigmoid().cpu() for chunk in inputs.split(2)])
            for (a, b, c, d), patch, (_, score) in zip(rectangles, predicted, proposals):
                a, b, c, d = a//2, b//2, (c+1)//2, (d+1)//2
                patch = F.interpolate(patch[None,None], size=(d-b,c-a), mode='bilinear', align_corners=False)[0,0]
                stored_crops.append((a, b, c, d, score, patch))
        times['roi_ms'] = (perf_counter()-start)*1000

        def fuse(score_floor):
            local, support = torch.zeros_like(base), torch.zeros_like(base, dtype=torch.bool)
            for a,b,c,d,score,patch in stored_crops:
                if score >= score_floor:
                    local[b:d,a:c] = torch.maximum(local[b:d,a:c], patch)
                    support[b:d,a:c] = True
            return local, support, torch.where(support, .65*local + .35*base, base)

        local, support, fused = fuse(0.)
        stages = dict(global_map=global_map, tiled=tiled, global_tile=base, roi_only=local, fused=fused,
                      roi_support=support.float())
        stages.update({f'roi_floor_{t:.2f}': fuse(t)[2] for t in roi_thresholds})
        dest = reference_geometry(image)
        stages = {name: on_reference(value, geometry, dest) for name, value in stages.items()}
        return stages, features, [{'score': s, 'box': b, 'crop_1536': rect} for (b, s), rect in zip(proposals, rectangles)], times, fused, geometry


def score_probabilities(values, valid):
    scores = values[valid]
    top = np.partition(scores, -64)[-64:]
    return [float(v) for v in [*np.quantile(scores, [0.50, 0.95, 0.99, 0.999]), top.mean(), scores.max()]]


def fitting_pixels(maps, gray, valid, target, rng):
    # Keep target pixels and sample both hard and uniformly distributed background pixels.
    foreground = np.flatnonzero(target & valid)
    hard = np.flatnonzero((maps['fused'] >= .30) & valid & ~target)
    background = np.flatnonzero(valid & ~target)
    def sample(indices, limit):
        return rng.choice(indices, min(indices.size, limit), replace=False)
    indices = np.unique(np.concatenate((sample(foreground, 512), sample(hard, 1024), sample(background, 1024))))
    return pixel_features(maps, gray, indices), target.ravel()[indices].astype(np.uint8)


def pixel_features(maps, gray, indices):
    names = ['global_map', 'tiled', 'roi_only', 'fused', 'roi_support']
    return np.column_stack([*(maps[key].ravel()[indices] for key in names), gray.ravel()[indices]])


def gray_reference(image):
    a,b,w,h = reference_geometry(image)
    gray = np.zeros((512,512), dtype=np.float32)
    gray[b:b+h,a:a+w] = np.asarray(image.resize((w,h), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    valid = np.zeros((512,512), dtype=bool)
    valid[b:b+h,a:a+w] = True
    return gray, valid


def fit_heads(rows):
    def fit(negative_aware):
        chosen = [r for r in rows if r['positive'] or negative_aware]
        x = np.concatenate([r['pixels'][0] for r in chosen])
        y = np.concatenate([r['pixels'][1] for r in chosen])
        w = np.where(y > 0, 2., 1.)
        solver = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        solver.fit(x, y, sample_weight=w)
        return solver
    matrix = np.stack([r['embedding'] for r in rows])
    labels = [r['positive'] for r in rows]
    scaler = StandardScaler().fit(matrix)
    classifier = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(scaler.transform(matrix), labels)
    return fit(False), fit(True), scaler, classifier


def matches(prediction, instances):
    if not len(instances):
        return [], []
    components, number = ndimage.label(prediction, structure=np.ones((3,3), dtype=int))
    if number == 0:
        return [False]*len(instances), [False]*len(instances)
    areas = np.bincount(components.ravel(), minlength=number+1)[1:]
    iou = []
    for instance in instances:
        overlap = np.bincount(components[instance], minlength=number+1)[1:]
        iou.append(overlap / np.maximum(1, areas + instance.sum() - overlap))
    iou = np.asarray(iou)
    def at(threshold):
        supported = iou >= threshold
        lhs, rhs = linear_sum_assignment(-(supported.astype(float) + iou / (len(instances)+1)))
        result = np.zeros(len(instances), dtype=bool)
        result[lhs] = supported[lhs, rhs]
        return result.tolist()
    return at(.10), at(.25)


def sample_metrics(prediction, target, valid, instances):
    prediction = prediction & valid
    n = int(prediction.sum())
    out = {'pixels': n, 'area': n/int(valid.sum())}
    if target is not None:
        tp = int((prediction & target).sum())
        truth = int(target.sum())
        lesion10, lesion25 = matches(prediction, instances)
        out.update(dict(tp=tp, truth=truth, dice=2*tp/max(1,n+truth), iou=tp/max(1,n+truth-tp),
                        precision=tp/max(1,n), recall=tp/max(1,truth), miss=tp==0,
                        lesion10=lesion10, lesion25=lesion25))
    return out


def summarize(rows, key):
    pos = [r['metrics'][key] for r in rows if r['positive']]
    neg = [r['metrics'][key] for r in rows if not r['positive']]
    def mean(items, fn):
        return float(np.mean([fn(x) for x in items])) if items else None
    def lesion(items, name):
        flags = [x for row in items for x in row[name]]
        return mean(flags, float)
    return {
        'n_positive':len(pos), 'n_negative':len(neg), 'n_lesions':sum(len(r['lesion10']) for r in pos),
        **{k:mean(pos, lambda m: m[k]) for k in ('dice','iou','precision','recall','miss')},
        'miss_count':sum(m['miss'] for m in pos),
        'lesion_10':lesion(pos,'lesion10'), 'lesion_25':lesion(pos,'lesion25'),
        'negative_any':mean(neg, lambda m:m['pixels']>0),
        'negative_area_event':mean(neg, lambda m:m['area']>=.001),
        'negative_mean_area':mean(neg, lambda m:m['area']),
    }


def gate(candidate, baseline, rows, key, *, individual):
    failures = []
    for name, okay in (
        ('negative_reduction_under_10pp', baseline['negative_area_event']-candidate['negative_area_event'] >= .10-1e-10),
        ('more_zero_overlap_cases', candidate['miss_count'] <= baseline['miss_count']),
        ('reduced_lesion_sensitivity_iou10', candidate['lesion_10'] >= baseline['lesion_10']),
        ('dice_drop_exceeds_2pp', candidate['dice'] >= baseline['dice']-.02),
        ('recall_drop_exceeds_2pp', candidate['recall'] >= baseline['recall']-.02),
    ):
        if not okay:
            failures.append(name)
    if individual:
        for row in rows:
            if row['positive'] and any(a and not b for a,b in zip(row['metrics']['fused']['lesion10'],row['metrics'][key]['lesion10'])):
                failures.append('previously_detected_lesion_lost')
                break
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.research
    historical = root/'segmentation_research_20261206'
    out = args.output
    config = load_json(out/'protocol.json')
    thresholds = config['candidates']
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    engine = Engine(device='cuda')
    assert all(digest(engine.root/a['file']) == a['sha256'] for a in engine.spec['models'].values())
    instrumented = Instrumented(engine)
    rng = np.random.default_rng(42)
    history = load_json(historical/'resolution_768/protocol.json')
    forbidden = set(history['protected_local_ids'] + history['excluded_publisher_test_ids'])
    known = historical/'v4_negative_context/probabilities_reference512.npz'
    with np.load(known, allow_pickle=False) as z:
        positive_ids = z['ids'].tolist()
        negative_ids = z['negative_ids'].tolist()
        archived = np.concatenate([z['probability'], z['negative_probability']])
        valid_reference = np.concatenate([z['valid'], z['negative_valid']])
        targets = z['target'].copy()
    assert positive_ids == history['development_ids'] and negative_ids == history['negative_development_ids']
    with np.load(historical/'pediurf_pretraining_r002/negative_supervision_preflight/genuine_instances_37.npz', allow_pickle=False) as z:
        assert positive_ids == z['ids'].tolist()
        instances = [z['instance_masks'][z['instance_image_index']==i] for i in range(37)]
    assert len(positive_ids)==37 and len(negative_ids)==48 and sum(map(len,instances))==42
    assert not (set(positive_ids+negative_ids) & forbidden)
    cohort = root/'fracatlas_audit/seg_cohort'
    mask_paths = {r['source_image']:cohort/r['mask'] for r in read_rows(cohort/'manifest.jsonl') if r['split']=='train'}
    neg_manifest = read_rows(historical/'pediurf_pretraining_r002/data/negative_manifest_verified.jsonl')
    assert set(negative_ids) == {r['image_id'] for r in neg_manifest if r['split']=='negative_dev'}
    reserves = {r['image_id'] for r in neg_manifest if r['split']=='negative_reserve'}
    archive = zipfile.ZipFile(root/'fracatlas_audit/FracAtlas.zip')
    meta = {r['image_id']:r for r in csv.DictReader(archive.read('FracAtlas/dataset.csv').decode('utf-8-sig').splitlines())}
    def hand_only(name):
        row = meta[name]
        return row['hand']=='1' and all(row[key]=='0' for key in ('leg','hip','shoulder','mixed','hardware','multiscan'))
    def get_image(name, positive):
        assert name not in (forbidden | reserves)
        folder = 'Fractured' if positive else 'Non_fractured'
        assert int(meta[name]['fractured']) == int(positive)
        with Image.open(io.BytesIO(archive.read(f'FracAtlas/images/{folder}/{name}'))) as source:
            return source.convert('L')

    study = [(name, True) for name in positive_ids] + [(name, False) for name in negative_ids]
    hashes = [prepare_hash(get_image(name, positive)) for name,positive in study]
    fit_pos = [name for name in history['train_ids'] if name in mask_paths and hand_only(name)][:48]
    fit_neg = [r['image_id'] for r in sorted((r for r in neg_manifest if r['split']=='negative_train'), key=lambda r:r['split_index'])][:48]
    assert len(fit_pos)==len(fit_neg)==48
    assert not set(fit_pos+fit_neg)&set(positive_ids+negative_ids)
    small_area = float(np.quantile([a.sum() for a in targets], .25))
    strata = {}
    for ix,(name, positive) in enumerate(study):
        label = 'negative' if not positive else 'small' if targets[ix].sum() <= small_area else 'hand_only' if hand_only(name) else 'other'
        strata.setdefault(label, []).append(ix)
    calibration_indices = {i for members in strata.values() for i in members[::2]}
    duplicates = []
    for i,a in enumerate(hashes):
        for j,b in enumerate(hashes[:i]):
            if near(a,b) or near(b,a):
                duplicates.append([j,i,a[0]==b[0],(i in calibration_indices)!=(j in calibration_indices)])
    fit = []
    removed = 0
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for name, positive in [(n,True) for n in fit_pos]+[(n,False) for n in fit_neg]:
        image = get_image(name, positive)
        marker = prepare_hash(image)
        if any(near(marker, other) or near(other, marker) for other in hashes):
            removed += 1
            continue
        maps, embedding, _, _, _, _ = instrumented.run(image, [])
        gray, valid = gray_reference(image)
        target = np.zeros(valid.shape, dtype=bool)
        if positive:
            a,b,w,h = reference_geometry(image)
            with Image.open(mask_paths[name]) as mask:
                target[b:b+h,a:a+w] = np.asarray(mask.convert('L').resize((w,h),Image.Resampling.NEAREST)) > 0
        fit.append(dict(positive=positive, pixels=fitting_pixels(maps, gray, valid, target, rng), embedding=embedding))
        if len(fit)%16==0:
            print('FIT_GPU',len(fit),flush=True)
    assert sum(r['positive'] for r in fit)>=30 and sum(not r['positive'] for r in fit)>=30
    pos_head, neg_head, scaler, classifier = fit_heads(fit)
    fit_seconds = perf_counter()-start
    fit_peaks = dict(allocated_mib=torch.cuda.max_memory_allocated()/2**20, reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    stages = ['global_map','tiled','global_tile','roi_only','fused']
    families = {}
    rows = []
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for i,(name,positive) in enumerate(study):
        tick = perf_counter()
        image = get_image(name,positive)
        maps, embedding, proposals, ms, fused, geometry = instrumented.run(image, thresholds['roi_detector_score_thresholds'])
        gray, valid = gray_reference(image)
        assert np.array_equal(valid,valid_reference[i])
        if i in (0,36,37,84):
            exact, deployed_geometry = engine.segment(image,return_reference=True)
            assert geometry == deployed_geometry
            assert torch.equal(fused, exact), float((fused-exact).abs().max())
        score = float(classifier.predict_proba(scaler.transform(embedding.reshape(1,-1)))[0,1])
        stage_diagnostics = {k:score_probabilities(maps[k],valid) for k in stages}
        top = stage_diagnostics['fused'][4]
        preds = {k:maps[k]>=.5 for k in stages}
        def add(family,name,mask):
            preds[name] = mask
            if i==0:
                families.setdefault(family, []).append(name)
        for t in thresholds['mask_thresholds']:
            add('mask_threshold', f'threshold_{t:.2f}', maps['fused']>=t)
        for t in thresholds['rejection_top64_score_thresholds']:
            add('calibrated_rejection', f'reject_top64_{t:.2f}', preds['fused'] & (top>=t))
        for t in thresholds['roi_detector_score_thresholds']:
            candidate_key = f'roi_floor_{t:.2f}'
            add('roi_filter', candidate_key, maps[candidate_key]>=.5)
        for t in thresholds['classification_gate_thresholds']:
            add('hard_classification', f'class_gate_{t:.2f}', preds['fused'] & (score>=t))
            add('protected_classification', f'class_keep_strong_{t:.2f}', preds['fused'] & (score>=t or top>=.80))
        indices = np.flatnonzero(valid)
        matrix = pixel_features(maps,gray,indices)
        for classifier_head,key in [(pos_head,'fit_positive_only'),(neg_head,'fit_negative_aware')]:
            mask = np.zeros_like(valid)
            mask.ravel()[indices] = classifier_head.predict_proba(matrix)[:,1]>=.5
            add('trained_pixel_head',key,mask)
        # Attribute only observed threshold crossings. This decomposes support,
        # not a causal diagnosis about a specific anatomical structure.
        a = preds['fused'] & valid
        b = preds['global_tile'] & valid
        target = targets[i] if positive else None
        if target is not None:
            a = a & ~target
            b = b & ~target
        attribution = {'retained_from_global_tile':int((a&b).sum()),
                       'added_by_roi_fusion':int((a&~b).sum()),
                       'removed_by_roi_fusion':int((b&~a).sum()),
                       'global_only_in_current_blend':int((a&b&preds['global_map']&~preds['tiled']).sum()),
                       'tiled_only_in_current_blend':int((a&b&preds['tiled']&~preds['global_map']).sum()),
                       'global_and_tile_in_current_blend':int((a&b&preds['global_map']&preds['tiled']).sum())}
        prior = archived[i]
        reference = (prior>=.5)&valid
        baseline = preds['fused']&valid
        row = dict(case=f'V4-{i+1:03d}',positive=positive,hand_only=hand_only(name),
                   small=bool(positive and target.sum()<=small_area),
                   split='calibration' if i in calibration_indices else 'review', stage_score_summary=stage_diagnostics,
                   proposals=proposals,image_classifier_score=score,pixel_attribution=attribution,stage_ms=ms,
                   roi_target_coverage=float(((maps['roi_support']>=.5)&target).sum()/max(1,target.sum())) if positive else None,
                   archived_mask_xor_pixels=int((reference^baseline).sum()),
                   archived_max_score_delta=float(np.max(np.abs(prior-maps['fused']))),
                   metrics={key:sample_metrics(mask,target,valid,instances[i] if positive else []) for key,mask in preds.items()},
                   total_ms=(perf_counter()-tick)*1000)
        rows.append(row)
        if len(rows)%10==0:
            print('DEV_GPU',len(rows),flush=True)
    study_seconds = perf_counter()-started
    keys = list(rows[0]['metrics'])
    partitions = {key:[r for r in rows if r['split']==key] for key in ('calibration','review')}
    partitions.update(development=rows, small_positive=[r for r in rows if r['small']],
                      hand_scope=[r for r in rows if r['hand_only']])
    cal = {key:summarize(partitions['calibration'],key) for key in keys}
    passes = {}
    for family, candidates in families.items():
        failures = {key:gate(cal[key],cal['fused'],partitions['calibration'],key,individual=False) for key in candidates}
        eligible = [key for key in candidates if not failures[key]]
        selected = min(eligible,key=lambda key:(cal[key]['negative_area_event'],-cal[key]['lesion_10'],-cal[key]['dice'],key)) if eligible else None
        passes[family] = dict(calibration_failures=failures, selected=selected)
    summaries = {name:{key:summarize(part,key) for key in keys} for name,part in partitions.items()}
    for record in passes.values():
        key = record['selected']
        if key:
            record['review_failures'] = gate(summaries['review'][key],summaries['review']['fused'],partitions['review'],key,individual=True)
    negative_rows = [r for r in rows if not r['positive']]
    raw_counts = {key:sum(r['pixel_attribution'][key] for r in negative_rows) for key in negative_rows[0]['pixel_attribution']}
    results = dict(gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                   driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
                   fit_counts={'positives':sum(r['positive'] for r in fit),'negatives':sum(not r['positive'] for r in fit),
                               'fit_excluded_identity_screen':removed},
                   identity={'development_exact_duplicate_pairs':sum(d[2] for d in duplicates),
                             'development_near_or_exact_pairs':len(duplicates),
                             'cross_calibration_review_near_or_exact_pairs':sum(d[3] for d in duplicates),
                             'flagged_pairs':[[f'V4-{d[0]+1:03d}',f'V4-{d[1]+1:03d}',d[2],d[3]] for d in duplicates],
                             'patient_ids_available':False},
                   gpu_fit_stage_seconds=fit_seconds,gpu_development_total_seconds=study_seconds,
                   fit_peak=fit_peaks,
                   development_peak={'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20},
                   forward_med_ms={k:float(np.median([r['stage_ms'][k] for r in rows])) for k in rows[0]['stage_ms']},
                   archived_negative_exact_masks=sum(r['archived_mask_xor_pixels']==0 for r in negative_rows),
                   archived_negative_xor_pixels=sum(r['archived_mask_xor_pixels'] for r in negative_rows),
                   classifier_review_auc=float(roc_auc_score([r['positive'] for r in partitions['review']],[r['image_classifier_score'] for r in partitions['review']])),
                   negative_pixel_attribution=raw_counts, small_mask_area_cutoff_pixels=small_area,
                   selection=passes, metrics=summaries)
    heads = {name:{'coefficients':model.coef_.tolist(),'intercept':model.intercept_.tolist()}
             for name,model in [('classification',classifier),('positive_only_pixel',pos_head),('negative_aware_pixel',neg_head)]}
    heads['classification_scaler'] = {'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()}
    write_json(out/'experimental-heads.json',heads)
    with (out/'cases.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    write_json(out/'results.json',results)
    print(json.dumps({k:results[k] for k in ('gpu','fit_counts','identity','gpu_development_total_seconds','archived_negative_exact_masks','negative_pixel_attribution','selection')},indent=2),flush=True)


if __name__ == '__main__':
    main()
