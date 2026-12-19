# V4 fracture segmentation reliability study

Two experimental rejection rules reduced false positives without adding missed lesions on the available development review slice. Neither was eligible for deployment. The rule based on the strongest 64 mask pixels merits the next independent test because it matched the protected classifier's reduction in substantial negative masks on review and requires no separate classifier. The deployed V4 weights, thresholds, workbench and baseline results remain unchanged.

## What was reproduced on the RTX 2050

Fresh inference reproduced foreground on **48/48** verified hand-flagged negatives. At least 0.1% of valid pixels were foreground in **46/48**. Compared with the archived 512-grid masks, 44 negatives were pixel-identical and each of the other four differed by one pixel. The instrumented 768-stage implementation matched deployed tensors exactly on four positive and negative cases. All nine distributed core assets passed their manifest hash checks.

On 37 previously used positive development views with 42 annotated lesions, fused V4 achieved **45.83% Dice, 34.52% IoU, 40.68% pixel precision and 61.04% pixel recall**. It matched 29/42 lesion instances at IoU ≥0.10 and 28/42 at IoU ≥0.25. Seven views had zero annotation overlap. Among the ten views in the small-annotation proxy subset, five had zero overlap and mean Dice was 19.0%.

The fit run captured features from 47 positive and 48 negative training views after one identity-screen exclusion. Fit inference and head fitting took 25.73 s. The 85 development cases took 28.37 s end to end including inference, score mapping and metric calculation. PyTorch peaked at 204.94 MiB allocated and 292 MiB reserved during both parts. Median proposal, global, tiled and ROI wall times were 28.1, 24.2, 94.6 and 46.0 ms respectively. The tiled branch was the largest measured forward component. [GPU receipt and raw aggregates](results.json)

## Where false positives came from

| Stage at threshold 0.5 | Negatives with ≥0.1% foreground | Whole development positive pixel recall |
| --- | ---: | ---: |
| Global | 37/48 | 38.83% |
| Tiled | 48/48 | 69.33% |
| Global/tile average | 39/48 | 45.52% |
| ROI-only | 47/48 | 57.58% |
| Fused V4 | 46/48 | 61.04% |

Of the 42,308 final foreground pixels across negatives, 18,779 were already above threshold in the global/tile average and **23,529 (55.6%) crossed threshold only after ROI fusion**. ROI fusion also removed 9,511 negative foreground pixels that the average would have retained. The dominant fault is therefore shared: early stages produce negative-image foreground, and ROI fusion increases the total. A stricter proposal threshold alone did not substantially reduce negative area events.

Proposal scores offered little separation. The median highest selected score was 0.9958 on positive views and 0.9888 on negative views. Median top-64 tile scores were 0.9994 and 0.9941, respectively. Final fusion separated those summaries more strongly (0.9920 versus 0.9035) while leaving high-scoring errors. These are raw model scores with no clinical probability interpretation. A second fresh GPU pass produced per-case and aggregate histograms in 0.05-wide score bins, including separate ROI-covered-pixel counts. [Raw score histograms](stage-histograms.json)

### Failure cases

- **V4-001** had 193 reference pixels and 465 predicted foreground pixels with zero intersection. No annotated pixel was in ROI support. V4-004, V4-007 and V4-023 showed the same coverage failure.
- **V4-003** and **V4-011** had full annotated ROI coverage and zero overlap after fusion. Proposal placement alone cannot explain their misses. V4-003 also belongs to the cross-partition similarity flag.
- **V4-013** had full ROI coverage; the global/tile average overlapped seven reference pixels, which the fused mask lost. This distinguishes an actual fusion loss from a view-mapping error.
- Each case record includes proposal geometry and scores, ROI coverage, quantiles, top-64 scores, foreground size, annotation intersection, component matches and candidate outcomes. [Anonymous per-case results](cases.jsonl)

## Candidate decision

| Candidate | Review negatives with ≥0.1% foreground | Review lesion sensitivity at IoU ≥0.10 | Review zero-overlap positives | Decision |
| --- | ---: | ---: | ---: | --- |
| Frozen V4 | 23/24 | 15/20 | 1/18 | Reference |
| Reject if mean of highest 64 valid fused scores is below 0.75 | 19/24 | 15/20 | 1/18 | Passed both internal gates |
| Reject if classifier score is below 0.50 and top-64 fused mean is below 0.80 | 19/24 | 15/20 | 1/18 | Passed both internal gates |
| Hard classifier gate at 0.50 | 8/24 | 9/20 | 8/18 | Reject, missed lesions |
| Negative-aware pixel head | 10/24 | 11/20 | 6/18 | Reject, missed lesions |
| Positive-only matched pixel head | 17/24 | 15/20 | 2/18 | Reject, pixel recall fell to 52.75% from 68.97% |
| ROI score floor at 0.50 | 23/24 | 15/20 | 2/18 | Reject, no negative-event benefit |
| Mask threshold at 0.60 | 19/24 | 15/20 | 2/18 | Reject, pixel recall fell to 62.00% |

Both rules preserved every positive mask on review. On calibration, top-64 rejection removed a mask on V4-013, and the protected classifier removed masks on V4-013 and the small-annotation V4-003. Those masks already had zero annotation overlap. Consequently, neither rule newly missed an annotated lesion on either slice. The stricter 0.85 top-64 rejection lost lesion sensitivity. The auxiliary image classifier's review AUROC was 0.641. This supports testing the simpler score-only rule first. [All candidates, failure conditions and full metrics](candidate-comparisons.md)

## Independence and integration decision

One positive–negative pair across calibration/review had similar image fingerprints and the same dimensions, but different decoded pixels. The normalized thumbnail correlation in stored orientation was 0.826. This is a possible duplicate or related acquisition with conflicting labels, pending provenance review. No exact decoded duplicate was found across the 85 cases. Both candidates still passed when both flagged cases were excluded with no reselection. Patient identity remains unverified. Calibration selection used only its own aggregate outcomes. Review masks were computed in the same GPU sweep and review aggregates were examined after selection. [Flagged-pair exclusion sensitivity](flagged-pair-sensitivity.json)

These are internal diagnostics using previously seen development data and a small review slice, with descriptive [paired bootstrap intervals](review-intervals.json). A clean, externally sourced patient-disjoint set with verified lesion masks and negatives is needed for a sensitivity noninferiority claim. Verified greenstick results remain unavailable. The original `Greenstick.jpg` was not recovered, and the local metadata does not supply subtype-verified fracture masks for this question. The small-annotation subset is a proxy only. The publisher test and protected reserves were not used for tuning or evaluation.

No model was integrated. The 14 existing application contract tests passed as a sanity check. The integration-triggered full application regression remains conditional on independent validation and a future deployment change. [Protocol](protocol.json) · [Methods and training provenance](methods-and-provenance.md) · [Model coefficients](experimental-heads.json) · [Successful run log](gpu-run.log) · [Initial failed run log](gpu-attempt-1.log)
