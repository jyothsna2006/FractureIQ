# Model evidence and independence

This audit checks the provenance and behavior of the frozen models and examines the evidence already on the laptop. It did not select thresholds, retrain models, or score a fresh independent cohort.

## Pediatric wrist classification and localization

The archived evaluation covers 748 pediatric wrist radiographs at a frozen classification threshold of 0.8802083135. The archived confusion matrix is internally consistent with the reported 96.26% accuracy, 94.69% sensitivity and 98.20% specificity.

| | Predicted fracture | Predicted negative |
| --- | ---: | ---: |
| Reference fracture | 392 | 22 |
| Reference negative | 6 | 328 |

AUROC was 98.89%. Detection AP50 was 80.32% and mAP50–95 was 34.50%. The gap matters: performance declined when the evaluation required tighter localization. The same receipt recorded detection precision of 84.30%, recall of 81.08%, and matched localization error (1 − IoU) of 0.2679. The UI’s 0.5 object display threshold and the classification threshold are different quantities. None of these scores establish case-level clinical risk.

The holdout contract freezes the epoch-8 joint checkpoint and its digest, a manifest digest, the threshold and the 748-image scope. The evaluator requires the same manifest digest and calls the dataset audit. The original selected checkpoint was verified locally. The per-record private holdout manifest was not present in the available checkout or holdout recipe directories, so this audit could not reproduce patient-disjointness, cross-source overlap, or acquisition-site independence. The recorded claim concerns the pediatric wrist cohort. There is no established adult wrist, new-site, elbow, or forearm generalization from those numbers.

Evidence: archived `wrist_holdout_results/FractureIQ_wrist_holdout/{frozen_contract,evaluation}.json`, original `results_v2/FractureIQ/audit.json`, and the checkout's `reports/final_metrics.json` and `wrist_holdout.py`.

## V4 fracture segmentation

| Evidence | Population and grid | Result |
| --- | --- | --- |
| Local release regression | Same 37 development positives, 768 reference grid | Mean Dice 0.45654079, matching the prior release report |
| Archived diagnostic | Same 37 development positives, 512 reference grid | Mean Dice 0.45834, mean IoU 0.34521, zero overlap in 7/37, no empty predictions |
| Archived diagnostic | 48 development negatives, 512 reference grid, threshold 0.5 | Foreground on 48/48, area ≥0.1% on 46/48, mean false-positive area 0.4106% |
| Publisher comparative set | 51 eligible positives of 63 available | Mean Dice 0.41436, mean pixel recall 0.69142, mean pixel precision 0.32995, zero Dice in 8/51 |

The 512 and 768 metrics use different grids and serve different checks. I independently recomputed the 512-grid numbers from the archived probabilities, validity masks and reference masks at the frozen threshold. The 37 cases contributed to development and can only support regression. The 51-case publisher subset was consumed in the V4-versus-reduced-model selection, so it cannot independently confirm the winner. The archived FracAtlas development audit screened exact and near duplicates. The new decoded-pixel check found zero exact within-split or cross-split duplicates across the 348/37 local split. Full patient identity and cross-dataset near-duplicate screening could not be verified from the available manifest. The negative-control evidence demonstrates that V4 can produce foreground without a reference fracture even at its frozen threshold.

Eligibility, device and acquisition heterogeneity, positive-only evaluation, and uncertain patient separation limit generalization. The elbow classifier/detector and radius/ulna classifier/subtype models retain development status. FleXray predicts anatomical structures and has no demonstrated validity for fracture-mask scoring or clinical measurements here.

Evidence: local `fracatlas_audit/seg_cohort/audit.json`, `segmentation_research_20261206/v4_negative_context/evaluation.json`, the checkout's `reports/final_metrics.json`, [archived metric recomputation](archived-metrics.json), [new measurements](measurements.json), and [release regression](release-smoke.json).

## Missing original case

`Greenstick.jpg` was not recovered in the locations searched, including the file lists of 40 ZIP archives. The case-specific fracture location and cause of the original mismatch are unresolved. The substitute comparison uses two unrelated public-dataset development radiographs already present locally. The midpoint split reproduced both separate-file masks pixel for pixel. Full-composite inference treated it as one image, changing both model context and the letterbox geometry. The full-composite output had left-panel IoU of 0.1745 and right-panel IoU of zero against the separate outputs. Those are agreement figures between predictions. The first separate output also had zero Dice and IoU against its publisher mask, even though its output dimensions matched. The exercise confirms two distinct issues: composition can change predictions, and correctly mapped pixels can still localize the wrong region. Neither finding identifies the cause for the missing original.

## Conditions for independent validation

Freeze a versioned, authorized cohort before inference. Verify patient and acquisition groups across model training, tuning and test data and screen cross-source exact and near-duplicate images. Include expert positive masks and fracture-negative studies, with region, age, source and positioning coverage matched to each claim. Predefine thresholds and exclusions. Report patient-level uncertainty, classification confusion, AP and matched IoU, positive Dice and IoU, and negative foreground and false-positive rates. Preserve the new cohort until the analysis plan is fixed and avoid choosing a model on it.
