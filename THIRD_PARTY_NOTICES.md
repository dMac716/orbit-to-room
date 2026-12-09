# DRAFT third-party notices

Nothing below is redistributed here and nothing is relicensed. License labels are those shown by the hosting service or the
source on 2026-12-08; check each before relying on it.

## Model architectures and public checkpoints

| Work | Source | License shown |
|---|---|---|
| Raster2Seq (Phung, Averbuch-Elor, arXiv:2602.09016) | https://github.com/Cornell-VAILab/Raster2Seq | code: MIT |
| Raster2Seq weights | https://huggingface.co/haopt/Raster2Seq | CC BY-NC 4.0 |
| MitUNet (Parashchuk, Kaspshitskiy, Karyakin, arXiv:2512.02413) | https://github.com/aliasstudio/mitunet | repository: MIT; weight terms not separately checked |
| CubiCasa5K (Kalervo et al., SCIA 2019) | https://github.com/CubiCasa/CubiCasa5k | LICENSE text: CC BY-NC 4.0 (names the dataset; weight terms unclear) |
| RoomFormer (Yue et al., CVPR 2023) | https://github.com/ywyue/RoomFormer | code: MIT; weight terms not checked |
| ResNet (He et al., CVPR 2016), U-Net (Ronneberger et al., MICCAI 2015), SegFormer (Xie et al., NeurIPS 2021) | published papers | architectures cited; pretrained weight terms depend on the distributor |
| GlobalBuildingAtlas (Zhu et al., ESSD 2025) | https://doi.org/10.5194/essd-17-6647-2025 | data not redistributed; see source terms |

## Software dependencies (installed by the user, not vendored)

Shapely (BSD-3-Clause), Matplotlib (Matplotlib license), pytest (MIT). Shapely uses the GEOS library (LGPL-2.1).

## Code audit

The scripts in `evaluation/` import only the dependencies above and the Python standard library. No source file from the
upstream model repositories is included. They were written for this release, following the matching and voting rules of the
project's own tools.
