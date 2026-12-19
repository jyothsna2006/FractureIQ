"""Image-level paired bootstrap on previously used development review data."""
import argparse
import json
from pathlib import Path

import numpy as np


def sample_interval(data, indices):
    interval = np.quantile(data[indices].mean(axis=1), [.025,.975])
    return dict(delta=float(data.mean()), percentile95=interval.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_directory',type=Path)
    args = parser.parse_args()
    path = args.report_directory
    rows = [json.loads(line) for line in (path/'cases.jsonl').read_text().splitlines()]
    groups = [[r for r in rows if r['split']=='review' and r['positive']==positive] for positive in (True,False)]
    pos, neg = groups
    generator = np.random.default_rng(20261219)
    n = 10000
    p_idx = generator.integers(len(pos),size=(n,len(pos)))
    n_idx = generator.integers(len(neg),size=(n,len(neg)))
    metrics = {}
    for key in pos[0]['metrics']:
        if key == 'fused':
            continue
        def positive(metric):
            return np.array([r['metrics'][key][metric]-r['metrics']['fused'][metric] for r in pos], dtype=float)
        def negative(metric):
            return np.array([metric(r['metrics'][key])-metric(r['metrics']['fused']) for r in neg], dtype=float)
        def delta_lesion(r):
            return sum(r['metrics'][key]['lesion10']) - sum(r['metrics']['fused']['lesion10'])
        lesion = np.array([delta_lesion(r) for r in pos])
        lesion_counts = np.array([len(r['metrics']['fused']['lesion10']) for r in pos])
        lesion_bootstrap = lesion[p_idx].sum(axis=1) / lesion_counts[p_idx].sum(axis=1)
        metrics[key] = {
            'dice':sample_interval(positive('dice'),p_idx),
            'pixel_recall':sample_interval(positive('recall'),p_idx),
            'negative_area_event':sample_interval(negative(lambda row:int(row['area']>=.001)),n_idx),
            'lesion_10':{'delta':float(lesion.sum()/lesion_counts.sum()),'percentile95':np.quantile(lesion_bootstrap,[.025,.975]).tolist()},
        }
    out = {'method':'paired image-level percentile bootstrap, resampled separately within positive and negative review cases',
           'replicates':n,'seed':20261219,'review_positive_n':len(pos),'review_negative_n':len(neg),
           'limitation':'Previously used development data with unverified patient separation. Intervals are descriptive and unadjusted for multiple comparisons.',
           'deltas_from_frozen_v4':metrics}
    (path/'review-intervals.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
