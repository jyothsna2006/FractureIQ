# FractureIQ

Research prototype for 2D radiograph fracture classification, localization, segmentation, and verified anatomical measurements. Target regions: wrist, forearm (radius/ulna), elbow. **Academic research only. Not a medical device or a clinical decision system.**

## Current evidence

| Task | Evaluation | Result |
|---|---|---|
| Pediatric wrist classification | Patient-separated frozen holdout (748 images) | 96.26% accuracy |
| Pediatric wrist fracture detection | Same holdout | 80.32% AP50 |
| Mixed-anatomy V4 fracture segmentation | Publisher development (37 images) | 45.68% Dice |
| V4 segmentation | Comparative publisher test (51 eligible of 63) | 41.44% Dice; 69.14% mean pixel recall |
| Reduced-cohort MiT-B0 | Same comparative test | 43.14% Dice; 61.00% mean pixel recall |

V4 was chosen using a predeclared comparative rule. The reduced model's 1.70-point Dice gain did not establish superiority and its recall dropped 8.14 points. The publisher test was consumed for final model selection; it is not an independent confirmation of the winner. FracAtlas patient independence was not established. Regional classifiers/detectors are development candidates. FleXray is experimental anatomical segmentation, not fracture-mask ground truth. Manual verification is required.

## Repository scope

This repository contains shared training/data modules, cleaned training notebooks, local research scripts, aggregate results, nine verified inference-only weight files and a self-contained local browser application. The original laptop research workspace is preserved. The original standalone React/FastAPI source was not recovered; the new local application uses Python HTTP serving and vanilla browser JavaScript. GPU integration, HTTP and Chrome interaction tests are documented in [the full system audit](reports/full_system_audit/README.md). The workbench includes image review, editable masks, and measured inference-stage previews. Phase 2 geometry and Phase 3 clinician support are planned, not implemented here.

## Environment and use

Create an isolated Python environment, install the appropriate PyTorch distribution for your hardware, then install the dependencies:

    python -m venv .venv
    python -m pip install -r requirements.txt
    python -m fractureiq.audit_cli --help
    python -m fractureiq.train --help

On Windows, activate the new environment before installing dependencies. GPU research used PyTorch 2.8.0+cu128 and transformers 4.57.6 on RTX 2050; dependency file is a compatibility range, not an independently reproduced lock. No training is run by repository preparation.

The Kaggle recipes retain their historical input layout. Embedded patient-selection files and source receipts were externalized; supply the original authorized files in a private Kaggle input named fractureiq-private-manifests. Do not substitute invented splits. Local experimental scripts expect the original private workspace and data/checkpoint layout; scripts are retained for research provenance, not advertised as turnkey from an empty clone. V6's exact notebook and frozen split manifests remain local. See reports/notebook_provenance.json for original hashes and sanitized Git-copy hashes.

## Assets and data governance

No radiographs, patient-level manifests, credentials, raw training checkpoints, datasets, logs or notebook outputs are staged. The nine selected inference-only Safetensors files are staged via Git LFS; they are bitwise equal to original model tensors and contain no optimizer state. The nine weight files are distributed for non-commercial research/evaluation under the NVIDIA SegFormer license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Original dataset terms remain source-specific. Verify source-specific license and permission before any redistribution. Keep research datasets and weight archives in an authorized private location. See reports/model_assets.json for artifact references and hashes; use scripts/verify_assets.py with the original research root to verify model members without training. FleXray weights are CC-BY-NC-4.0; do not assume commercial rights. The external ONNX asset is ignored by Git and may be fetched separately after reviewing the original terms.

## Development roadmap

1. Preserve the frozen Phase 1 model choices; complete browser interaction testing and repository release review.
2. Implement calibrated 2D measurements with verified bone landmarks, uncertainty and manual correction.
3. Evaluate clinician-facing decision support without autonomous diagnosis or treatment recommendations.

New dataset discovery may be documented separately; no new annotations are assumed. No further model selection using the comparative test. Do not enable clinical use.

## Run the local application

Install Git LFS, then retrieve the staged model assets after cloning the repository:

    git lfs install
    git lfs pull

Activate the Python environment described above and run:

    python -m fractureiq.app serve --port 8765

Open http://127.0.0.1:8765 in a browser. The server binds to loopback only. Select the correct anatomical region, upload an authorized radiograph, and request research inference. Pediatric wrist classification is explicitly scoped to pediatric cases. Forearm subtype requires manually confirmed fracture and the original paired-view order. V4 and FleXray are experimental; review every prediction and use manual mask correction rather than trusting automated boundaries.

For optional anatomy weights, review the upstream CC-BY-NC-4.0 model terms, then run:

    python scripts/fetch_flexray.py --accept-research-terms

All nine model checksums, architecture mappings and original checkpoint hashes are in models/manifest.json. Weights total 132.1 MB. The optional external model is 203.3 MB. See reports/release_smoke_test.json for the GPU smoke-test receipt (nine passed checks, including 37 development cases for V4 regression parity). The original comparative test was not reopened. This is not a fresh performance validation. No training is required for inference.
