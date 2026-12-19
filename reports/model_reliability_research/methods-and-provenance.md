# Methods and provenance

## Frozen system and training history

The audit runs the released Safetensors components using the original V4 model definitions, input scaling, proposal selection, Hann-weighted tile stitching, fusion weights and 0.5 mask threshold. The lab runner captures unrounded probability maps on the common 512 reference grid and compares its 768 staged probabilities against the deployed engine with exact tensor equality on four positive/negative cases. It also compares every new mask and score map to the archived development reference. Case output IDs are report-local aliases.

The historical V4 global and tile segmentation paths were fitted in the FracAtlas positive-mask development pipeline. The tiled recipe sampled positives around annotated fracture pixels and random background tiles from the same selected images. The ROI refiner used predicted crops associated with that same positive-image training pool, and learned background within crops. These negatives are different from verified fracture-negative whole views. The proposal component and regional classifiers have separate training objectives. Their scores cannot establish that the fused segmentation discriminates negative images. A verification of V4 against full negative views was absent from its selection endpoint.

The archived negative-context ledger has 128 screened negatives for fit, 48 for development, and 48 held in reserve. The older negative-supervision studies provide a warning about the tradeoff. One increased negative area false-positive incidence by 4.17 percentage points while improving development Dice by 0.0281. Another reduced the negative area-event rate by 66.67 percentage points but lost 0.1170 Dice before application of a classifier gate. The archived V4 threshold sweep selected 0.5 and failed its negative-reduction criterion. These were previous protocols and are listed as context rather than included as matched new V4 candidates. The R004 conflict-controlled continuation protocol targets V6 and supplies no V4 training receipt. [Prior experiments and cohort metadata](provenance.json)

## Negative-aware experiment

The diagnostic run fits two small logistic pixel heads over frozen V4 scores, ROI support and grayscale. Both use the same positive images, fitted features, sampling schedule and foreground weighting. The second also learns from independently assigned fit negatives. This is a supervised negative-aware adaptation of how V4 outputs are combined. The backbone and original segmentation heads stay frozen. Different head coefficients are stored for reproduction. The classification-guidance experiment uses a separate image-level logistic classifier over standardized pooled features from the frozen global encoder. It is a hand-domain diagnostic probe, not a substituted regional classifier or an age-validated probability.

## Case definitions and uncertainty

- Any visible foreground and the 0.1%-of-valid-image event answer different questions. The latter reduces sensitivity to single-pixel artifacts and is a diagnostic threshold rather than a clinical limit.
- Positive-image Dice, IoU, precision and recall are macro averages. A zero-overlap case means there is no intersection at any pixel with the reference fracture mask.
- Lesion-level sensitivity uses annotated individual lesions. It matches 8-connected predicted components one-to-one with reference instances at IoU 0.10 and 0.25. References outside the valid image rectangle are excluded by the frozen study grid. A lesion missed at IoU 0.10 can still have partial pixel intersection.
- ROI attribution measures whether fused foreground crosses 0.5 where the global/tiled average did not, and whether pixels assumed positive by the global/tiled stage are removed by ROI fusion. It does not identify the underlying anatomy or label error.
- Review confidence intervals use a paired bootstrap of cases, stratified by positive/negative status and with lesions clustered by image. They omit patient-clustering correction because the necessary identities are unavailable. The intervals are descriptive and unadjusted for the number of comparisons.

## Independence, subtle fractures and greenstick cases

The fit partition uses archived training entries and verified negative-training cases. Calibration and review are disjoint subdivisions of the familiar development cohorts. The frozen V4 models had already been evaluated on these original development partitions. The FracAtlas metadata has neither a patient ID nor fracture morphology labels. The current run screens whole decoded pixels and 64-bit gradient hashes with mirror/inversion variants for fit-versus-development leakage and reports within-development flags. It cannot rule out same-patient different-view leakage, cropped duplicates, or an image-similarity miss.

The earlier local dataset audit screened several source families with additional normalized, crop, rotation and mirror signatures. The PediURF and PediaSHF-DX sources lacked genuine fracture pixel masks suitable for independent segmentation scoring, and cross-source patient clearance remained unresolved. The 63-image publisher set was previously used for V4 selection. The local reserve's earlier use cannot be excluded. The present study did not open pixels from the publisher, protected-local, or negative-reserve cases. There is no established patient-disjoint accession list for a new independent benchmark here.

The original `Greenstick.jpg` remains unavailable. The available OrthoFrac metadata lists visibility levels, but its fracture-type column has location/encounter categories and no greenstick labels. This does not make it a verified greenstick segmentation cohort. For subtle-fracture sensitivity the experiment reports the lowest quartile of annotated positive area as a small-lesion proxy. Small annotation size does not establish low visibility, fracture morphology or diagnostic subtlety.

## Reproduction

Use the existing CUDA virtual environment and start from checkout commit `54d017f` or a descendant with the same model code and assets. From the checkout, put the checkout root on `PYTHONPATH` and run `run_study.py --research <existing-research-workspace> --output <new-directory>`, with a copy of `protocol.json` in the new directory. Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=2` as used in the run. Run `paired_review_intervals.py <new-directory>` on the resulting anonymous case records. The runner needs the existing private local dataset archives and manifests. These are not copied into the report.

The initial instrumented run aborted when a loop variable for an ROI candidate overwrote the case name. The correction renamed that variable without changing case allocations, candidate settings or evaluation gates. Its failure receipt is included with the successful run's log.
