# Architecture and examiner demonstration

## Data flow

```mermaid
flowchart LR
    A[Local image file] --> B[Loopback HTTP JSON]
    B --> C[Validate and decode]
    C --> D[Review each view]
    D --> E[Eligible regional models]
    D --> F[V4 segmentation]
    D --> X[Optional FleXray bone masks]
    E --> G[Same-view review and trace]
    F --> G
    X --> G
    G --> H[Reviewed PNG and research JSON]
```

The app uses static HTML, CSS and Canvas in Chrome and a Python loopback HTTP server. Pillow or pydicom validates and decodes the input. The user chooses the body region. An explicitly confirmed midpoint split is a crop operation with no layout detection. Separate views run independently, with the paired forearm subtype available on the primary result only when view order and a fracture have been confirmed. The browser keeps manual edits independently for each view.

Regional models use 512 px aspect-preserving grayscale letterboxing and ImageNet channel normalization. Pediatric wrist uses one joint forward pass, followed by classification thresholding and box postprocessing. Elbow uses separate development classifiers and detectors. Forearm has a development radius/ulna classifier and ordered two-view subtype model at 384 px.

The V4 proposal stage uses a 1536 px canvas, with a detector fed a 512 px version. Global and tiled segmentation share a 768 px canvas. The global branch runs at 512 px and the tile branch blends nine 384 px predictions with overlapping Hann weights. V4 averages those two score maps. Local predictions refine up to three proposal crops. Inside covered pixels the fusion weights are 65% local and 35% global/tiled. The engine removes padding and resamples to the original view, then applies the 0.5 threshold. Preview image brightness represents the model score, and the original-size binary mask is a separate output. GPU weights load on demand and clear after each view. The optional CPU ONNX session remains available after its first run.

## Demonstration sequence

1. Open the workbench and confirm it reports CUDA. Tell the examiner that the example is synthetic or use a specifically authorized local research case.
2. Import a primary and secondary file. Show regional eligibility. In the wrist example, leave pediatric confirmation unchecked first to demonstrate the scope guard. A synthetic example may exercise the guarded research path when clearly labeled as a test of the interface.
3. Run V4 with stage previews selected. Compare Original, Overlay, Mask only and Model input. Zoom, pan and return to Fit. Toggle detection boxes and change mask opacity.
4. Draw and erase on the predicted mask. Undo the last edit, switch views, return to confirm edits were retained, then reset. Export PNG and JSON and explain that the JSON carries the original and reviewed masks separately.
5. Open Execution trace. Inspect proposal crops, global and tiled scores, local refinement, fusion and the restoration/threshold order. Show the message for a skipped stage and explain that timings arrive only after the backend completes.
6. Open Model evidence. Compare AP50 with mAP50–95 and distinguish a held-out wrist result, a segmentation development regression, and a publisher set consumed for model selection. Discuss why the negative-control findings matter.

## Viva questions

| Question | Points to cover |
| --- | --- |
| Why letterbox the input? | Preserve aspect ratio and record offsets for mapping back to source coordinates. |
| Why distinguish V4 proposals from displayed boxes? | Proposals choose regions for the segmentation branch. Display boxes come from eligible regional detectors. |
| Which stages are measured? | Backend stage wall times including model load when relevant. Serialization and browser rendering are separate from the sum displayed in the trace. |
| How do you ensure the output mask aligns? | Use the saved content window to remove padding, resample to original dimensions, threshold there, and reject mismatched overlay dimensions. |
| Why can a composite and separate files differ? | Full-composite scaling, position and surrounding content change the model input. Explicit crops with identical pixels reproduced separate-file results on the tested pair. |
| How do Dice and IoU differ? | Dice is twice the intersection divided by both mask sizes added together. IoU divides the intersection by the union. Report their aggregation conventions. |
| Why is the wrist holdout different from V4 development parity? | The wrist result was evaluated under a recorded frozen holdout contract. The 37 cases were reused development data. |
| Why is a 99% model score insufficient? | It is a model output in a restricted research scope. Calibration, external validity and per-case correctness are separate. |
| What does the concurrency guard protect? | It admits one analysis at a time, including image decode and model execution. The separate GPU lock preserves engine state for direct callers. |
| How do you distinguish an edited mask? | The raw prediction remains in the result, and the edited mask is exported with a flag showing that it was manually edited. |
