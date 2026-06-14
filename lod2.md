# LOD2 Workflow v3

This document is the source of truth for the new workflow.

## Goal

Build building footprints from orthophoto and LAS data, then clean them into a footprint set that is ready for later LoD-2 work.

## Core idea

- Use YOLO for building detection
- Use SAM for mask extraction from YOLO boxes
- Clean the mask output into polygons
- Validate the outlines with nDSM
- Prepare roof-segmentation samples from validated outlines and roofline priors
- Prepare experiment plans for UNet and SegFormer baselines

## Stage flow

1. `check-inputs`
2. `clip-aoi`
3. `terrain`
4. `prepare-aoi-overview`
5. `tile-orthophoto`
6. `train-yolo-detection`
7. `infer-yolo-detection`
8. `sam-segment`
9. `qc-sam-masks`
10. `polygonize-outline`
11. `simplify-outline`
12. `orthogonalize-outline`
13. `validate-outline`
14. `roof-structure-prior`
15. `extract-rooflines`
16. `prepare-roof-segmentation-dataset`
17. `prepare-roof-segmentation-experiments`
18. `summarize-run`

## Human in the loop

The review point is after `validate-outline`.

Use manual inspection only for outlines that are clearly weak, shifted, or badly matched to nDSM.

The roof-segmentation branch is meant to turn validated outlines into `RGB + nDSM + roof mask` crops for the main roof-area model.
Roofline or ridge extraction should stay as a separate later branch if we decide to train a dedicated line model.
Use the `lod2_vlm` environment for the full training stage, then run `train-roof-segmentation` without `--experiment-names` to train every prepared baseline.
If the SegFormer dependencies are missing, install them first with `scripts/install_roof_segmentation_deps.ps1`.

## Important parameters

- Tile size: `1024`
- Tile overlap: `256`
- YOLO model: `yolo11s.pt`
- YOLO inference backend: `roboflow`
- Roboflow API key env: `ROBOFLOW_API_KEY`
- Roboflow dataset: `data/lod2.yolov11/data.yaml`
- Expected split layout: `train/` and `valid/` under `data/lod2.yolov11/`
- SAM model: `vit_b`
- SAM checkpoint: `models/sam/sam_vit_b_01ec64.pth`
- Terrain filter: `CSF`

## Output location

All generated results should live under:

```text
data/runs/<run-id>
```
