# Per-tile counts behind the headline validation figures

```
python results/recompute.py
```

| File | Content |
|---|---|
| `tile_counts.csv` | matched, predicted and reference rooms per validation tile for the five pinned pipelines and their votes (no size cutoff) |
| `raster2seq_vote_tile_counts.csv` | the same for the five Raster2Seq networks and their vote (this study's scorer ignores predictions under 100 model pixels) |
| `any_pipeline_found.csv` | reference rooms found by at least one of the five pipelines (uses the reference; diagnostic only) |
| `deployment_window_counts.csv` | counts for the deployment-style window study; its building and window numbers are not linked to the other files |

Tile and building identifiers are random, except in the window file, which uses anonymous running numbers. The files hold counts only: no geometry, drawings, names or weights.

**What this does and does not show.** The script reproduces the aggregation and the building-level statistics from the
counts. It cannot check the reference labels or the matching that produced the counts, and it says nothing about unseen
buildings or other sites. All figures are validation results used also to choose settings; lettering was reduced, not
removed. The two count conventions above differ, so do not compare values across the first two files.

The Raster2Seq-against-others intervals the script prints are uncorrected. The paper applies a Holm correction over 32
contrasts and calls the comparisons with MitUNet-200 and the U-Net unresolved, even where one uncorrected interval here
excludes zero.
