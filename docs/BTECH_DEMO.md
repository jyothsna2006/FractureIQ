# Local B.Tech demonstration

Open the workbench at [127.0.0.1:8765](http://127.0.0.1:8765) and select **Demo cases**. The gallery is configured on the original laptop. Every selection sends the source images to the ordinary local inference endpoint. Publisher references use a distinct canvas and findings section. The checkbox for the experimental overlay and the **Mask only** view keep V4 separate from the primary results.

## Recreate the local library

The demo uses already downloaded CC BY 4.0 archives from four publishers. The original image bytes and selected references are installed in ignored `app/demo_cases/`. They are intentionally absent from Git. From the repository root, run the builder with the existing environment and the two local source directories.

```powershell
python scripts/prepare_demo_cases.py --research <FractureIQ-research-root> --archives <existing-GRAZ-and-PediURF-archives> --library app/demo_cases --receipt <private-receipt-path>
```

The researcher should visually inspect images before using a rebuilt gallery. The builder selects the original twenty views, assigns display aliases, writes derived thumbnails and normalizes reference coordinates. The case receipt includes source archive members and their hashes. Keep it with the local evidence.

| Dataset | Reference and scope |
| --- | --- |
| [GRAZPEDWRI-DX](https://doi.org/10.6084/m9.figshare.14825193) | Pediatric wrist ages from original filenames and fracture boxes from the publisher XML. |
| [OrthoFrac-XR](https://doi.org/10.6084/m9.figshare.32021085) | Publisher age, region, and image-level label. No reference box or mask in the selected case records. |
| [PediURF](https://doi.org/10.6084/m9.figshare.29998954.v2) | Publisher training folders, ordered front/side views, and paired location label. |
| [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012) | Hand-flagged development images with COCO polygon masks and boxes or a verified publisher negative. The gallery skips pediatric wrist classification/detection for unknown age. |

The five-minute sequence uses **wrist-02** for a matching box, **wrist-04** for a missed fracture, **ortho-02** for the adult elbow path, **pair-proximal** for two-view subtype, and **v4-02** and **v4-01** for contrasting mask results. **wrist-05** illustrates why the experimental V4 layer remains separate: both the publisher and the eligible wrist detector had no fracture boxes, while V4 produced foreground.

The local evidence is illustrative. It contains some cases from familiar training or development sources, and the inferred findings remain academic research outputs.
