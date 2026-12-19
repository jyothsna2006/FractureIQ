# Five-minute integrated B.Tech demonstration

Start with the [live workbench](http://127.0.0.1:8765). Keep the local evidence open as a fallback if the machine is unavailable.

| Time | Show live | Explain |
| --- | --- | --- |
| 0:00–0:35 | Demo cases and CUDA status. | FractureIQ brings model evidence and separately reviewed geometry into one research workbench. The selected cases illustrate outputs and limitations. |
| 0:35–1:20 | Select **wrist-02**. Compare the original, model box and **Reference**. Use **Mask only** if showing V4, then return to Overlay. | Classification and localization used true pediatric eligibility. The box is an AI prediction and the publisher reference is a separate layer. V4 is experimental. |
| 1:20–2:35 | Select **ortho-04**, enable **FleXray bone masks**, rerun, then **Open view in Geometry Lab**. Pick the experimental **radii** label. Fit two shaft ROIs and compare Original with Boundary overlay. | Four-neighbor anatomy contour, PCA covariance and dominant eigenvector. The two axes describe selected regions only. A reviewed angle is suppressed until the check is made. Show the saved PCA screenshot if time is tight. |
| 2:35–3:45 | Select **pair-midshaft**, switch to **Side (lateral)**, open the view in the lab, and mark two landmarks on each visibly angled shaft segment. Approve the two axes and export JSON/PNG. | Explain θ = acos of the absolute dot product of unit vectors. The front and lateral projections gave different values. The angle is a 2D relation between selected axes. |
| 3:45–4:25 | Open the saved Chrome screenshot for **wrist-04**, or reproduce the broad ROI failure live. | Cast, superimposition and adjacent structures create competing edges. The selected ROI fit was rejected and no angle was shown. |
| 4:25–5:00 | Return to the AI **Execution trace** and show the geometry equation panel or saved export. | Report the working AI outputs and initial Phase 2 feasibility. Further work needs observer reproducibility, anatomical-mask checks, marked reference angles and calibration before reporting physical measurements. |

For repeatable evidence, the saved JSON files contain the selected endpoints and any PCA windows in pixel coordinates. Use those files to explain why the numeric results differ between projections. The demo does not require reproducing the same measurement to a fraction of a degree by eye.
