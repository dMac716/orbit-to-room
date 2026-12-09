# Settings of the five pinned pipelines (as printed in the paper)

| Pipeline | Training and inference settings |
|---|---|
| Raster2Seq | 1,000 epochs; three views; two-of-three vote; 35-corner cap |
| MitUNet-40 | 40 epochs; eight-view probability average; threshold 0.8 |
| MitUNet-200 | 200 epochs; eight-view probability average; threshold 0.7 |
| ResNet34 U-Net | 200 epochs; eight views; threshold 0.45; growth 6; area 400 |
| CubiCasa5K | 30 epochs; one pass; threshold 0.4; growth 6; area 600 |

Growth and minimum area are in each decoder's pixel frame (640 pixels for CubiCasa5K, 512 for the U-Net).
One checkpoint per row, so seed variation is not estimated. Settings were chosen on the validation tiles, unequally.

| Study | Settings |
|---|---|
| Five-network Raster2Seq vote | five 1,000-epoch networks; three-of-five vote at polygon IoU 0.5; one view each; CPU decoding |
| Cross-pipeline votes | polygons clustered at IoU 0.5; the emitted polygon is the cluster medoid |
| Deployment-style windows | 60 validation pages; 127 reference-aligned tiles against 88 windows cut without reference geometry; scored inside labelled regions |
