# FractureIQ Geometry Lab

The Geometry Lab is part of the normal [FractureIQ workbench](http://127.0.0.1:8765). Run a case or select one of the existing **Demo cases**, switch to the desired view, and click **Open view in Geometry Lab**. The lab receives the decoded grayscale radiograph for that view, with its demo ID, dataset, region, and view label. A direct local raster or the clearly labeled synthetic fixture can also be opened from the lab. The companion server is only used to reproduce the archive's standalone tests.

## Exact startup on the review laptop

```powershell
Set-Location -LiteralPath 'C:\Users\SAMPATH\Documents\FractureIQ-git'
& 'C:\Users\SAMPATH\Documents\FractureIQ\local_gpu_preflight\.venv\Scripts\python.exe' -B -m fractureiq.app serve --port 8765
```

If the server is already running, open the local address without starting a second process. The installed demo library lives in the ignored `app/demo_cases/` directory. See [the local demo setup](BTECH_DEMO.md) for archive locations and rebuilding the gallery.

## Workflow

1. Choose Sobel intensity candidates or supply a matching, opaque, black-and-white binary anatomy mask. If **FleXray bone masks** was enabled in the workbench for this view, its label outputs also appear in the anatomy selector. FleXray inputs are labeled experimental. Publisher fracture masks and V4 outputs are not passed into the anatomy selector.
2. Choose **Extract boundaries**. Use **Original**, **Boundary overlay**, or **Boundary only** to inspect alignment. Original omits both the boundary and axes.
3. Choose **Fit ROI A** or **Fit ROI B** and select opposite corners around a shaft. The teal and amber axes are computed from the dominant eigenvectors of the selected pixel distributions. The lab refuses insufficient or nearly isotropic supports. Select **Mark axis A** or **Mark axis B** to place manual endpoints.
4. Inspect the image and both axes, then confirm review. Only approved axes yield an acute axis difference in the image plane. Changing an axis, undoing, resetting, or recomputing boundaries clears the previous review.
5. Export research JSON or the current PNG. The JSON records the working and source image dimensions, working-grid and source-grid endpoints, boundary method, threshold or mask provenance, review state, and the angle when approved. Larger workbench views are resampled to fit the lab's four-million-pixel cap. The angle uses endpoints mapped back to the original raster coordinate aspect ratio.

The mathematical panel explains the Sobel norm, covariance and projected dot-product angle. Its boundary percentile is based on nonzero Sobel magnitudes. The reported angle is undirected, acute and specific to the visible projection. It does not quantify physical displacement, 3D angulation, severity, or anatomical validity. No millimeter measurements are produced.

## Browser and regression tests

The additive package is in `phase2_demo/`. Its geometry math tests and Python companion tests can run unchanged against the package contract. The supplied browser test accepts `FRACTUREIQ_CHROMIUM` for the browser executable and uses locator assertions compatible with the existing CSP. The integrated lab uses the same geometry library and controller on port 8765.

```powershell
node --test phase2_demo/tests/geometry.test.cjs
python -B -m unittest discover -s phase2_demo/tests -p 'test_*.py' -v
python -B -m unittest discover -s tests -p workbench_contract.py -v
python -B -m unittest discover -s tests -p test_demo_library.py -v
```

To reproduce the real-image browser evidence, keep the server at port 8765, install Python Playwright and Pillow in a tooling environment, and point `FRACTUREIQ_CHROMIUM` at the local Chrome executable. Run `python -B tests/verify_geometry_browser.py --baseline <prior-BTech-evidence-directory> --output <new-local-evidence-directory>`. The baseline directory is the extracted `evidence/` folder from the prior B.Tech review bundle. The supplied package's standalone test uses the same Chrome setting.
