# Third-party attribution and model-use terms

## Selected model weights

All nine files in models/final/ are fine-tuned derivatives of the NVIDIA SegFormer MiT-B0 pretrained encoder (nvidia/mit-b0), converted to inference-only Safetensors. The NVIDIA Source Code License for SegFormer applies to these weights and their derivatives. Use is restricted to non-commercial research or evaluation under section 3.3. The complete upstream license is included in [licenses/NVIDIA-SegFormer.txt](licenses/NVIDIA-SegFormer.txt). No blanket permissive license is asserted.

- NVIDIA / Xie et al., SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers (2021): https://arxiv.org/abs/2105.15203
- Pretrained model: https://huggingface.co/nvidia/mit-b0
- Original project: https://github.com/NVlabs/SegFormer

## Dataset acknowledgements

- GRAZPEDWRI-DX: https://doi.org/10.6084/m9.figshare.14825193.v2
- FracAtlas: https://doi.org/10.6084/m9.figshare.22363012.v7
- PediURF: https://doi.org/10.6084/m9.figshare.29998954.v2
- PediaSHF-DX: https://doi.org/10.6084/m9.figshare.29322869.v2
- OrthoFrac-XR: https://github.com/tabib-arham/OrthoFrac-XR

Credit the original authors and consult original source-specific usage terms. GRAZPEDWRI-DX and FracAtlas describe CC BY 4.0 in their original papers. No raw radiographs, patient manifests or original training checkpoint archives are distributed here. This is not legal or clinical clearance.

## Optional external model

FleXray (https://huggingface.co/VictorButoi/flexray) is external and is not redistributed here. Consult its CC-BY-NC-4.0 terms before downloading. Anatomical masks are not fracture masks.
