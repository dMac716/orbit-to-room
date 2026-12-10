# From Orbit to Room: Toward Geospatial Digital Twins from Architectural Drawings and Global Building Footprints

Dave MacDonald and Ryan Daugherty, University of California, Davis

> **This repository is provided for noncommercial academic research and educational purposes under a restrictive source-available license. Commercial use, redistribution, and commercial integration require prior written authorization from the applicable rights holders. Trained model checkpoints and production infrastructure are not included in this release.**

This is the companion repository of the paper: a limited research release, not the full reconstruction platform. Maintained by the authors.

**Contents:** [At a glance](#at-a-glance) · [From footprint to rooms](#from-footprint-to-rooms) · [Method](#method) · [Models](#model-families-investigated) · [Next](#what-we-will-pursue) · [Results](#cross-model-comparison) · [Agreement](#agreement-as-a-reliability-signal) · [Deployment](#deployment-degradation) · [Geography](#geographic-registration-and-footprints) · [Scope](#scope-of-the-evidence) · [Run the code](#quick-start)


**Project proposal:** the one-page proposal this work started from is in [`proposal/`](proposal/MAE298_project_proposal.pdf).

## At a glance

| Question | What we found (validation data) |
|---|---|
| Can room polygons be recovered from campus drawings? | Yes: a five-network Raster2Seq vote reaches macro F1 **0.818** at IoU 0.5 |
| Can different pipelines help each other? | Yes: a three-of-five vote reaches pooled F1 **0.828**, above 0.803 for the best single pipeline |
| Where is the largest opportunity? | Drawing-window selection: mean pooled F1 is **0.751** with reference-guided crops and **0.598** with automated ones |
| How far does the campus inventory reach? | **55,460** predicted rooms on 1,337 floors of 806 buildings |

Settings were chosen on the validation data, and a held-out test score is future work. [RESULTS.md](RESULTS.md) gives intervals and conditions.

## Summary

Global building datasets describe where buildings are and what their exteriors look like. Architectural archives can add what is inside.
We show how to connect the two. Using 567 institutional drawing pages paired with 29,406 CAD-derived room polygons, we adapted five
neural model families and built a pipeline from drawing to geographically placed, multistory room geometry. A five-network Raster2Seq
ensemble reaches macro room F1 0.818 at IoU 0.5 on 127 validation tiles from 25 buildings. Pipelines make partly different errors, so
agreement between them is a promising reliability signal. We measure the cost of automating drawing-window selection, identify what
limits geographic placement, take a first step to a second site, and assemble 55,460 predicted rooms across 806 buildings, with the
provenance of each recorded.

## From footprint to rooms

![From campus footprint to predicted rooms and floors, RMI](figures/rmi_progression.png)

**About this figure.** Rooms in (d) to (f) are stored predictions of the campus-adapted Raster2Seq pipeline (one network,
three views, two-of-three vote). These drawings are recorded in the training split, so nothing here measures accuracy. Printed
text was not reliably removed from the model inputs (floors 2 and 3 were run on text-exposed input). Placement comes from the
solver's own acceptance rule, not a survey; the footprint and rooms are shifted for display to match the aerial image. Floor
spacing in (f) is schematic.

![Exterior view of the RMI 3-D scene with solar arrays](figures/rmi_scene.png)

**Demonstration, not verified.** Exterior view of a 3-D scene with a solar-array layer (blue). The arrays were traced by an AI model from a
2022 orthophoto and are estimates; heights and photo-informed details are estimates too. Where interiors appear in other views
of this scene they come from campus CAD records, not from the models; none are shown here.

## Method

![Method overview](figures/method.png)

## Model families investigated

| Family | Representation | Use in this study |
|---|---|---|
| Raster2Seq | polygons generated corner by corner | adapted to campus drawings; input raised from 256 to 512 pixels |
| MitUNet | Mix Transformer encoder, attention U-Net decoder (released for walls) | retrained to predict separated room interiors |
| CubiCasa5K | multitask segmentation network | released network, room and structure channels regrouped and fine-tuned |
| ResNet34 U-Net | segmentation (interior, boundary, background) | trained from an ImageNet-pretrained encoder |
| RoomFormer | query-based polygons | exploratory only; not in the common comparison |

Upstream code and weights are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Our trained models are **not** released.

## Contributions

Multi-architecture adaptation; experimental characterization of training and inference; evidence of complementary errors;
quantification of a deployment gap; analysis of geographic identifiability; provenance-aware multistory organization; and a
preliminary external-domain study. The contribution is the end-to-end study and what it shows about making these parts work together.

## Dataset and scale

- 567 institutional drawing pages with 29,406 CAD-derived room polygons, rendered as 960 tiles with 33,052 room annotations.
- Building-disjoint split: 225 training buildings (690 tiles), 25 validation buildings (127 tiles, 4,385 tile room annotations), 38 test buildings (143 tiles).
- Evaluation tiles are cut using the reference geometry, which deployment does not have.
- 1,102 scheduled GPU jobs, 1,179 allocated GPU-hours (allocation, not utilization).

## Cross-model comparison

All campus scores are on **validation** data that also informed selection; **no test score is reported**. Residual lettering remains in model input. Intervals are 95% percentile intervals over buildings with networks and settings fixed. Macro and pooled F1 are not interchangeable.

**Macro F1 at IoU 0.5**

| Pipeline | | F1 |
|---|---|---|
| Raster2Seq | `████████████████████████` | 0.815 |
| MitUNet, 200 epochs | `████████████████████████` | 0.791 |
| ResNet34 U-Net | `████████████████████████` | 0.788 |
| MitUNet, 40 epochs | `███████████████████████` | 0.757 |
| CubiCasa5K | `████████████████████` | 0.668 |

Full pipelines with their own decoders, one checkpoint each; not an isolated architecture comparison.

| Pipeline | Macro F1 @.5 | Macro F1 @.7 | Pooled F1 @.5 | Pooled F1 @.7 |
|---|---|---|---|---|
| Raster2Seq (1,000 epochs, three views) | .8146 | .7018 | .8026 | .6790 |
| MitUNet (40 epochs) | .7571 | .6295 | .7451 | .6178 |
| MitUNet (200 epochs) | .7908 | .6819 | .7835 | .6757 |
| ResNet34 U-Net (200 epochs) | .7879 | .6883 | .7852 | .6864 |
| CubiCasa5K (30 epochs) | .6681 | .5266 | .6531 | .5198 |

Contrasts against MitUNet-200 and the U-Net were unresolved, which does not establish equivalence.

### One drawing, several pipelines

![Four campus-trained pipelines on the same RMI drawing](figures/rmi_pipelines.png)

Stored corpus-run output of four campus-trained pipelines on one RMI drawing from the training split; checkpoints and settings of
these runs are not necessarily those of the pinned comparison. No reference is shown, and polygon counts are outputs, not accuracy.

## Training and inference

- Five-network Raster2Seq vote (three of five): macro F1 0.8181 at IoU 0.5 (precision 0.8520, recall 0.7868); 0.7122 at IoU 0.7.
- Three-view fusion: mean macro F1 0.7700 to 0.8153, paired gain 0.0453 [0.0362, 0.0559].
- MitUNet eight-view average: +0.0624 [0.0523, 0.0729] pooled F1. 200 over 40 epochs: +0.0710 [0.0579, 0.0870].
- CubiCasa5K, 120 versus 30 epochs: +0.0749 [0.0218, 0.1420] macro F1.
- Thresholds and checkpoints in several of these studies were selected on the scored tiles.
- **Negative results:** weight averaging, larger inputs, crop fusion, auxiliary heads, an overlap-penalty fine-tune, room-type
  supervision and substitute footprint sources were not adopted or showed no improvement. "Not shown" does not mean no effect.
  RoomFormer reached only .1503 and .2892/.1812 validation pooled F1@.5 under its own scoring conventions; no cause was established.

![Training studies, part 1](figures/training_raster2seq_mitunet.png)
![Training studies, part 2](figures/training_unet_cubicasa.png)
![Views and windows](figures/views_and_windows.png)

## Heterogeneous combination

Exploratory; includes post hoc analyses.

| Set | Precision | Recall | F1 @.5 | F1 @.7 |
|---|---|---|---|---|
| Best single (Raster2Seq) | .833 | .774 | .803 | .679 |
| Three of five | .888 | .775 | .828 | .735 |
| Two of four families | .839 | .801 | .819 | .717 |
| Three of four families | .908 | .728 | .808 | .726 |

- Three of five exceeds the best single pipeline by .025 [.004, .042], mainly by removing false positives.
- One vote per family: two of four gains .017 [-.003, .032] and three of four .006 [-.013, .020]; **neither is resolved**.
- Intervals are not adjusted for multiple comparisons, and nothing isolates architectural diversity.
- Oracle diagnostic (uses the reference; not an ensemble): crediting any pipeline gives recall 0.896 against 0.802 for the best.

## Agreement as a reliability signal

Precision at IoU 0.5 by number of supporting pipelines: .085 (1), .317 (2), .626 (3), .788 (4), .953 (5).
This is not a calibrated confidence and no threshold was validated independently.

![Agreement](figures/agreement.png)
![Recovery patterns](figures/recovery_patterns.png)

## Deployment degradation

| Input | | Mean pooled F1 |
|---|---|---|
| Reference-aligned tiles | `███████████████████████` | 0.751 |
| Windows without reference | `██████████████████` | 0.598 |

- On 60 validation pages, five single networks: mean pooled F1 0.7512 on reference-aligned tiles, 0.5977 on windows cut without
  reference geometry; gap 0.1535 [0.0533, 0.2572].
- Restoring lettering to validation images: mean macro F1 0.7671 to 0.6744.

## Geographic registration and footprints

- 32 previously read validation references; agreement with campus GIS, **not survey**. Classical outlines: 19 accepted, all
  coarse-correct. Raster2Seq outlines: 20 accepted, 16 coarse-correct, two catastrophic. Neither superiority nor equivalence is shown.
- At the coarse level, no arm beat a rule that never opens a sheet.
- Development run over 3,097 pages (Raster2Seq arm): 1,355 sent to review as ambiguous, 1,005 with only a half-turn alternative.
- Replacing campus footprints with GlobalBuildingAtlas: coarse-correct records 356 to 332; **not adopted**. This does not show the atlas is less accurate.
- Wrong-footprint control (shape only): closest look-alike accepted 155 times against 277 for the assigned footprint; AUC 0.65
  (look-alike) against 0.84 (random). Acceptance does not identify a building.

![Wrong-footprint control](figures/wrong_footprint_roc.png)

## External domain (preliminary)

One apartment site, 40 reference rooms drafted by an AI session and reviewed by one author; lettered scans, no surveyed truth,
no intervals, not comparable with campus figures. Room F1 at IoU 0.5.

| Family | Released, raw | Released, stretched | Adapted, raw | Adapted, stretched |
|---|---|---|---|---|
| Raster2Seq, seed 10 | .36 | .41 | .64 | .70 |
| Raster2Seq, seed 9 | (same) | (same) | .56 | .70 |
| CubiCasa5K | .21 | .23 | .43 | .48 |
| MitUNet (released model predicts walls, converted to rooms) | .00 | .00 | .08 | .09 |
| ResNet34 U-Net | none | none | .28 | .36 |

Placement against atlas footprints, LiDAR and imagery abstained for all of 23 buildings. In a separate unscored trial on four
historic buildings the solver reported "registered" for 13 of 16 records and also for 20 of 48 fits to another building's footprint.

## Corpus-scale reconstruction and provenance

55,460 predicted rooms on 1,337 floors of 806 buildings. Room numbers on 30,005 rooms (54.1%), none checked against truth.
12,076 rooms jointly have solver acceptance, no doubtful-scale flag, a number and derived floor spacing; 5,408 under the
stricter two-source identity branch. **These are coverage counts, not verified accuracy.**

![Provenance coverage](figures/provenance_coverage.png)
![Method](figures/method.png)

## Scope of the evidence

- Campus scores are validation results, which also guided model and setting choices.
- Lettering was reduced in model inputs; some remains.
- Evaluation tiles are cut with reference geometry; closing that gap is a research target.
- Corpus counts describe coverage; accuracy there is still to be measured.
- The second-site study is a first step: one site, 40 reference rooms.

## What we will pursue

1. **Automate the drawing window.** Learned region and window selection, aimed at the largest gap we measured.
2. **Turn agreement into confidence.** Calibrate cross-pipeline support so reviewers see the uncertain rooms first.
3. **Verify independently.** A second annotator, a uniform independent test, and placement control points.
4. **Travel to new sites.** Fix models and sites in advance and measure transfer.
5. **Connect rooms to operations.** Associate reconstructed interiors with building energy data for digital-twin and resilience research.

## Repository contents

- [RESULTS.md](RESULTS.md): principal results with their qualifications
- [protocol/](protocol/): **how the figures were measured**: excerpts of the scoring, voting, decoding and split-check code, plus a text-in-image alert, with steps and file formats
- [evaluation/](evaluation/): small scripts for polygon IoU, matching, macro and pooled F1, geometry checks, drawing and a voting example
- [examples/](examples/): **synthetic** inputs (not drawings from the study)
- [figures/](figures/): aggregate plots, the method diagram and three RMI graphics
- [results/](results/): per-tile counts and a script that recomputes the headline validation figures
- [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), [LICENSE](LICENSE), [DATA_LICENSE.md](DATA_LICENSE.md), [CITATION.cff](CITATION.cff)
- [index.html](index.html): the same results as an interactive page (clone, then open in a browser; not hosted yet)

## Where to start

To repeat the test method on your own data, follow [protocol/README.md](protocol/README.md).

1. Check the numbers: `python results/recompute.py` (needs numpy only).
2. Read the scoring rules: [metrics.py](evaluation/orbit_eval/metrics.py).
3. Try the synthetic example below.

## Quick start

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd evaluation
python -m orbit_eval.evaluate ../examples/reference.json ../examples/pred_a.json
python -m orbit_eval.vote --min-votes 2 --out ../vote.json ../examples/pred_a.json ../examples/pred_b.json ../examples/pred_c.json
python -m orbit_eval.visualize ../examples/reference.json ../vote.json tile_1 ../overlay.png
python -m pytest -q
```

## Demonstration dataset

**Forthcoming.** A small Hugging Face demonstration dataset (`orbit-to-room-demo`) is planned. Its contents have not been chosen; nothing is published yet. Any example predictions will not come from the best-performing models of the study.

## Release status

Initial limited release. Apart from a few selected campus graphics and the anonymous per-tile counts, no institutional drawings, reference geometry, model predictions on institutional data or
trained weights are included. [results/](results/) recomputes the headline statistics from per-tile counts; it does not reproduce inference or the reference labels. [protocol/](protocol/) holds the matching and voting code.
