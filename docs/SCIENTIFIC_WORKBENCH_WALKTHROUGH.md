# Five-minute examiner walkthrough

Open [the live workstation](http://127.0.0.1:8765). Toggle **Presentation** for a projector and keep the results visible in the inspector.

| Time | What to show |
| --- | --- |
| 0:00–0:40 | Open **Demo cases**, filter to Wrist and select **wrist-02**. Explain that each selection runs fresh frozen inference on the laptop. |
| 0:40–1:35 | On the radiograph switch between **Prediction**, **Publisher reference**, **Original** and **Mask only**. Cyan identifies modeled boxes, amber identifies the publisher annotation, and coral identifies experimental V4. Show the model score and the detection count. |
| 1:35–2:10 | Open **Execution trace**. Select V4 proposals, tiled segmentation and ROI fusion. Show the measured stages and images. Select file decoding or coordinate restoration to show a measured stage without a preview. |
| 2:10–3:40 | Open **ortho-04**, expand **Case setup**, enable experimental FleXray anatomy and rerun. Transfer the view to **Geometry Lab**, open **Image and boundaries**, then choose the radii mask. Fit two shaft ROIs. Toggle anatomy fill and ROIs independently. Approve both axes only after inspecting them. Show the large projected-angle display and the matching view label. |
| 3:40–4:30 | Use the saved cast-obscured wrist evidence or reproduce its two rejected PCA ROIs. Explain how disagreement between edges and the shaft makes the numerical fit unreliable. The lab leaves the angle blank. |
| 4:30–5:00 | Expand **Export geometry** and export PNG and JSON. Open **Model evidence** and distinguish archived evaluation cohorts from this selected case demonstration. |

The reviewed angle describes two operator-selected 2D axes in the current projection. Different projections and landmark choices can yield different values. The software remains scoped to academic research.
