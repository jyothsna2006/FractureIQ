"""Independently aggregate the existing frozen development output without exporting samples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.archive.open('rb') as source:
        archive_digest = hashlib.file_digest(source, 'sha256').hexdigest()
    with np.load(args.archive, allow_pickle=False) as arrays:
        positive_valid = arrays['valid']
        negative_valid = arrays['negative_valid']
        positive_scores = arrays['probability']
        negative_scores = arrays['negative_probability']
        positive = (positive_scores >= 0.5) & positive_valid
        negative = (negative_scores >= 0.5) & negative_valid
        reference = arrays['target'] & positive_valid
        assert np.array_equal(positive, arrays['pred'] & positive_valid)
        assert np.array_equal(negative, arrays['negative_pred'] & negative_valid)
        positive_ids = set(arrays['ids'].tolist())
        negative_ids = set(arrays['negative_ids'].tolist())

    axes = (-2, -1)
    intersection = (positive & reference).sum(axis=axes)
    union = (positive | reference).sum(axis=axes)
    positive_count = positive.sum(axis=axes)
    reference_count = reference.sum(axis=axes)
    negative_count = negative.sum(axis=axes)
    negative_area = negative_count / negative_valid.sum(axis=axes)
    assert (union > 0).all() and (reference_count > 0).all()
    output = {
        'scope': 'Frozen V4 archived development outputs on 512 reference grid, no new inference',
        'archive_sha256': archive_digest,
        'threshold': 0.5,
        'positive_cases': len(intersection),
        'negative_cases': len(negative_count),
        'shared_positive_negative_image_ids': len(positive_ids & negative_ids),
        'positive_mean_dice': float(np.mean(2 * intersection / (positive_count + reference_count))),
        'positive_mean_iou': float(np.mean(intersection / union)),
        'positive_mean_recall': float(np.mean(intersection / reference_count)),
        'positive_zero_overlap_count': int(np.count_nonzero(intersection == 0)),
        'negative_any_foreground_count': int(np.count_nonzero(negative_count)),
        'negative_at_least_0_1_percent_foreground_count': int(np.count_nonzero(negative_area >= .001)),
        'negative_mean_foreground_fraction': float(negative_area.mean()),
    }
    args.output.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
