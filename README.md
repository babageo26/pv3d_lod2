# YOLO + SAM Building Footprint Pipeline

This repository prepares building footprints from orthophoto and LAS data for LoD-2 work.

The new workflow is:

1. Check inputs
2. Clip AOI
3. Generate terrain rasters
4. Create an AOI overview
5. Tile the orthophoto for labeling and training
6. Train YOLO on labeled tiles
7. Run YOLO inference on tiles or sliced full orthophoto windows
8. Prompt SAM with YOLO boxes
9. QC SAM masks
10. Polygonize, simplify, orthogonalize, and validate outlines
11. Build roof-segmentation crops and roof-area masks
12. Prepare UNet and SegFormer experiment plans

## Data layout

- Raw inputs stay outside the repo in `../data/raw`
- Generated outputs are written under `data/runs/<run-id>`
- Roboflow training data is stored outside the repo at `../data/lod2.yolov11/data.yaml`
- The dataset root is `../data/lod2.yolov11/`, and `train/`, `valid/`, plus optional `test/` are supported by the current training setup

## Recommended stage order

```powershell
python -m src.cli init-run --config config/config.yaml --run-id demo_v1
python -m src.cli check-inputs --config config/config.yaml --run-id demo_v1
python -m src.cli clip-aoi --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli terrain --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli prepare-aoi-overview --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli tile-orthophoto --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli train-yolo-detection --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli infer-yolo-detection --config config/config.yaml --run-id demo_v1 --sliced-full-orthophoto --overwrite
python -m src.cli sam-segment --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli qc-sam-masks --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli polygonize-outline --config config/config.yaml --run-id demo_v1 --qc-passed-masks-only --overwrite
python -m src.cli simplify-outline --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli orthogonalize-outline --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli validate-outline --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli roof-structure-prior --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli extract-rooflines --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli prepare-roof-segmentation-dataset --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli prepare-roof-segmentation-experiments --config config/config.yaml --run-id demo_v1 --overwrite
python -m src.cli summarize-run --config config/config.yaml --run-id demo_v1 --overwrite
```

## Notes

- `infer-yolo-detection` can use either the local Ultralytics model or the Roboflow hosted model, depending on `yolo.inference_backend` in `config/config.yaml`.
- For full orthophoto testing, prefer `--sliced-full-orthophoto`. It produces one full-orthophoto preview and one merged detection layer, but internally keeps image detail by processing overlapping windows.
- In sliced full-orthophoto mode, detections are merged in full-image coordinates first. The pipeline then writes `merged_*.png` crops and metadata for SAM, so segmentation uses one merged object crop instead of repeatedly masking each source slice.
- `--full-orthophoto` is available for direct single-image inference, but it can miss buildings because a large orthophoto must be reduced before the model sees it.
- Training should still use labeled crops or tiles, not one giant orthophoto. A full orthophoto is useful for final evaluation, while smaller labeled images are better for learning building shapes.
- If you use Roboflow hosted inference, set `ROBOFLOW_API_KEY` in your environment first.
- `sam-segment` uses the YOLO detection boxes by default.
- `polygonize-outline --qc-passed-masks-only` keeps the polygon stage focused on the cleanest masks first.
- `validate-outline` checks the final outlines against nDSM geometry.
- `roof-structure-prior` and `extract-rooflines` add the roof-level context used by the roof-segmentation branch.
- `prepare-roof-segmentation-dataset` exports `RGB`, `nDSM`, and `0/1` masks for roof-area training.
- Roofline and ridge extraction can stay as a separate later branch if you want to train a dedicated line model.
- `prepare-roof-segmentation-experiments` writes the baseline plans for `UNet/EfficientNet-B3` and `SegFormer`.
- `train-roof-segmentation` runs the full roof-segmentation training pass. Use the `lod2_vlm` environment and omit `--experiment-names` to train every prepared baseline.
- If `transformers` and `safetensors` are missing, run `scripts/install_roof_segmentation_deps.ps1` first.
