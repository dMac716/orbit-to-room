# Test protocol

The code that defines how the study's validation figures were measured. These are excerpts of the research code, with the
source file, commit and checksum in each header. Model loading, training, inference, registration, data access and compute
orchestration are **not** included. All rights reserved (see `../LICENSE`).

## Steps

| # | Step | Code | Settings in the study |
|---|---|---|---|
| 1 | Flag drawing images that still carry readable text | `text_check.py` | a generic check supplied for this release; the study's own text handling is not included |
| 2 | Cut tiles; split by building; check for leaks | `split_check.py` | 225 / 25 / 38 buildings (train / validation / test) |
| 3 | Turn probability maps into polygons (MitUNet decoder) | `mask_decode.py` | thresholds in `../results/SETTINGS.md` |
| 4 | Fuse Raster2Seq views | `view_vote.py` | views identity, horizontal flip, vertical flip, mapped back; two of three; 35-corner cap |
| 5 | Vote across five Raster2Seq networks | `seed_vote.py` | three of five at IoU 0.5 |
| 6 | Score Raster2Seq figures | `score_tiles.py` | model frame 512; predictions under 100 model pixels dropped; IoU 0.5 and 0.7 |
| 7 | Compare and vote across pipelines | `cross_pipeline_vote.py` | no size cutoff; medoid of each cluster |
| 8 | Building-level intervals and aggregate checks | `../results/recompute.py` | 2,000 draws (seed 0); window study 10,000 draws |
| 9 | Multiple-comparison correction | `holm.py` | Holm step-down |

## File formats

**Reference** (COCO style): `images[]` with `id`, `file_name`, `width`, `height` and `source.caan` (a building identifier; any
string works); `annotations[]` with `image_id`, `category_id`, `segmentation` = `[[x1, y1, x2, y2, ...]]` in tile pixels.

**Predictions**: one JSON file per tile holding a list of `{"image_id": 1, "category_id": 0, "segmentation": [[x, y], ...]}` in
the model's resize-and-pad frame. An empty prediction is a file `<image_id>.json` containing `[]`.

```python
import json, score_tiles as S                      # run from this folder
coco = json.load(open("val.json"))
out = S.score(coco, S.load_preds("predictions/"), T=512, min_model_px=100.0, thr=0.5)
print(out["room"]["macro"], out["room"]["pooled"])
```

## What was checked for this release

Run against the study's stored predictions, `score_tiles.py` with `seed_vote.py` reproduced all 1,524 rows of
`raster2seq_vote_tile_counts.csv`, and `cross_pipeline_vote.py` all 2,540 rows of `tile_counts.csv`. Those predictions and
references are not distributed. The other modules were only checked to import, with small synthetic tests for some.

## What you must supply or rebuild

- Your own drawings and room references, and the placement of references on drawings.
- Trained models (upstream code is listed in `../THIRD_PARTY_NOTICES.md`; our weights are not released).
- Tile cutting, and the window selection of the deployment study (not included).
- Decoders for the ResNet34 U-Net and CubiCasa5K rows (not included; their settings are in `../results/SETTINGS.md`).

`text_check.py` needs the Tesseract program installed. Inputs should be free of labels; the study reduced lettering before
modelling, and how it did so is not part of this release.
