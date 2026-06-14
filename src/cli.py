from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from src.utils.config import PipelineConfig, load_config, resolve_project_path
from src.utils.io_utils import ensure_directory, write_json


PLANNED_STAGES: dict[str, str] = {
    "check-inputs": "Validate orthophoto, LAS, and AOI inputs.",
    "clip-aoi": "Clip orthophoto and LAS to the AOI.",
    "terrain": "Generate DTM, DSM, and nDSM from the clipped LAS.",
    "prepare-aoi-overview": "Create a reduced AOI overview image.",
    "tile-orthophoto": "Tile the orthophoto into 1024 px patches for labeling and inference.",
    "train-yolo-detection": "Train a YOLO building detector from labeled tiles.",
    "infer-yolo-detection": "Run YOLO detection on tiles, a direct full orthophoto, or sliced full orthophoto windows.",
    "sam-segment": "Prompt SAM with YOLO detection boxes to create building masks.",
    "qc-sam-masks": "Score and classify SAM masks before polygonization.",
    "polygonize-outline": "Convert accepted SAM masks into raw building polygons.",
    "simplify-outline": "Simplify raw polygons.",
    "orthogonalize-outline": "Orthogonalize simplified polygons into final outlines.",
    "validate-outline": "Validate final outlines against nDSM geometry.",
    "roof-structure-prior": "Estimate roof structure priors from validated building outlines.",
    "roof-aspect-prior": "Estimate roof orientation from nDSM aspect inside validated outlines.",
    "extract-rooflines": "Extract roofline candidates from orthophoto crops inside building outlines.",
    "prepare-roof-segmentation-dataset": "Export RGB, nDSM, and roof masks for roof-segmentation training.",
    "prepare-roof-segmentation-experiments": "Generate UNet and SegFormer experiment manifests from the roof dataset.",
    "train-roof-segmentation": "Train the roof-segmentation baselines from the prepared dataset.",
    "prepare-roofline-training-dataset": "Export RGB, nDSM, and roofline masks for roofline training.",
    "prepare-roofline-training-experiments": "Generate experiment manifests for roofline training.",
    "train-roofline-model": "Train the roofline extraction models from the prepared dataset.",
    "finalize-lod2-summary": "Write the final nDSM-limited LoD-2 working summary.",
    "build-lod2-viewer": "Create a local HTML viewer for LoD-2 review.",
    "build-lod2-web-viewer": "Create Folium and Cesium LoD-2 review viewers.",
    "reconstruct-roof-faces": "Reconstruct 3D roof face polygons from manual rooflines and nDSM.",
    "init-run": "Create a new run folder and standard subdirectories.",
    "snapshot-config": "Snapshot config files for reproducibility.",
    "summarize-run": "Summarize the outputs of a run.",
}


def _load_env_file(project_root: Path) -> None:
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except Exception:
        with env_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return
    load_dotenv(env_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lod2-yolo-sam-pipeline",
        description="YOLO + SAM building-footprint pipeline for orthophoto-based LoD-2 preparation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ["check-inputs", "clip-aoi", "terrain", "prepare-aoi-overview", "tile-orthophoto", "train-yolo-detection", "infer-yolo-detection", "sam-segment", "qc-sam-masks", "polygonize-outline", "simplify-outline", "orthogonalize-outline", "validate-outline", "roof-structure-prior", "roof-aspect-prior", "extract-rooflines", "prepare-roof-segmentation-dataset", "prepare-roof-segmentation-experiments", "train-roof-segmentation", "prepare-roofline-training-dataset", "prepare-roofline-training-experiments", "train-roofline-model", "finalize-lod2-summary", "build-lod2-viewer", "build-lod2-web-viewer", "reconstruct-roof-faces", "init-run", "snapshot-config", "summarize-run"]:
        stage_parser = subparsers.add_parser(command, help=PLANNED_STAGES.get(command))
        stage_parser.add_argument("--config", required=True)
        stage_parser.add_argument("--overwrite", action="store_true")
        stage_parser.add_argument("--run-id")
        if command == "sam-segment":
            stage_parser.add_argument("--objects", nargs="+")
        if command == "infer-yolo-detection":
            stage_parser.add_argument("--tiles", nargs="+")
            stage_parser.add_argument("--full-orthophoto", action="store_true")
            stage_parser.add_argument("--sliced-full-orthophoto", action="store_true")
        if command == "polygonize-outline":
            stage_parser.add_argument("--objects", nargs="+")
            stage_parser.add_argument("--qc-passed-masks-only", action="store_true")
            stage_parser.add_argument("--from-sam-report", action="store_true")
        if command == "extract-rooflines":
            stage_parser.add_argument("--objects", nargs="+")
        if command == "prepare-roof-segmentation-dataset":
            stage_parser.add_argument("--objects", nargs="+")
        if command == "prepare-roof-segmentation-experiments":
            stage_parser.add_argument("--experiment-names", nargs="+")
        if command == "train-roof-segmentation":
            stage_parser.add_argument("--experiment-names", nargs="+")
            stage_parser.add_argument("--epochs", type=int)
            stage_parser.add_argument("--image-size", type=int)
        if command == "prepare-roofline-training-dataset":
            stage_parser.add_argument("--objects", nargs="+")
        if command == "prepare-roofline-training-experiments":
            stage_parser.add_argument("--experiment-names", nargs="+")
        if command == "train-roofline-model":
            stage_parser.add_argument("--experiment-names", nargs="+")
            stage_parser.add_argument("--epochs", type=int)
            stage_parser.add_argument("--image-size", type=int)
        if command == "reconstruct-roof-faces":
            stage_parser.add_argument("--building-ids", nargs="+")
    return parser


def _run_root(config: PipelineConfig, run_id: str) -> Path:
    return (config.project_root / "data" / "runs" / run_id).resolve()


def _apply_run_paths(config: PipelineConfig, run_id: str) -> PipelineConfig:
    values = dict(config.values)
    paths = dict(values["paths"])
    root = Path("data") / "runs" / run_id
    paths.update(
        {
            "interim": str(root),
            "processed": str(root / "processed"),
            "output": str(root / "validation"),
            "logs": str(root / "validation" / "logs"),
            "metadata": str(root / "validation" / "metadata"),
            "tiles": str(root / "tiles"),
            "label_tiles": str(root / "label_tiles"),
            "yolo": str(root / "yolo"),
            "aoi_overview": str(root / "aoi_overview"),
            "sam_masks": str(root / "sam_masks"),
            "polygons": str(root / "polygons"),
            "validated_outline": str(root / "validated_outline"),
            "roof_segmentation": str(root / "roof_segmentation"),
            "orthophoto_aoi": str(root / "preprocessed" / "orthophoto_aoi.tif"),
            "las_aoi": str(root / "preprocessed" / "las_aoi.las"),
            "aoi_boundary": str(root / "preprocessed" / "aoi_boundary.gpkg"),
            "dtm": str(root / "processed" / "dtm.tif"),
            "dsm": str(root / "processed" / "dsm.tif"),
            "ndsm": str(root / "processed" / "ndsm.tif"),
            "clip_aoi_report": str(root / "validation" / "clip_aoi_report.json"),
            "input_check_report": str(root / "validation" / "input_check_report.json"),
            "terrain_report": str(root / "validation" / "terrain_report.json"),
            "orthophoto_aoi_overview": str(root / "aoi_overview" / "orthophoto_aoi_overview.jpg"),
            "orthophoto_aoi_overview_metadata": str(root / "aoi_overview" / "orthophoto_aoi_overview_metadata.json"),
            "aoi_overview_report": str(root / "validation" / "aoi_overview_report.json"),
            "tiling_report": str(root / "validation" / "tiling_report.json"),
            "yolo_train_report": str(root / "validation" / "yolo_train_report.json"),
            "yolo_inference_report": str(root / "validation" / "yolo_inference_report.json"),
            "yolo_detection_results": str(root / "yolo" / "yolo_detection_results.json"),
            "yolo_detection_bbox": str(root / "yolo" / "yolo_detection_bbox.gpkg"),
            "yolo_detection_preview": str(root / "yolo" / "yolo_detection_preview.jpg"),
            "sam_segmentation_report": str(root / "validation" / "sam_segmentation_report.json"),
            "sam_mask_overlay_preview": str(root / "sam_masks" / "sam_mask_overlay_preview.jpg"),
            "sam_mask_qc_report": str(root / "validation" / "sam_mask_qc_report.json"),
            "sam_mask_qc_passed": str(root / "sam_masks" / "sam_mask_qc_passed.geojson"),
            "sam_mask_qc_review": str(root / "sam_masks" / "sam_mask_qc_review.geojson"),
            "sam_mask_qc_rejected": str(root / "sam_masks" / "sam_mask_qc_rejected.geojson"),
            "sam_mask_qc_preview": str(root / "sam_masks" / "sam_mask_qc_preview.jpg"),
            "raw_building_polygon": str(root / "polygons" / "raw_building_polygon.geojson"),
            "polygonize_report": str(root / "validation" / "polygonize_report.json"),
            "simplified_building_outline": str(root / "polygons" / "simplified_building_outline.gpkg"),
            "simplification_report": str(root / "validation" / "simplification_report.json"),
            "final_building_outline": str(root / "polygons" / "final_building_outline.gpkg"),
            "orthogonalization_report": str(root / "validation" / "orthogonalization_report.json"),
            "outline_polygon_overlay_preview": str(root / "polygons" / "outline_polygon_overlay_preview.jpg"),
            "outline_validation_report": str(root / "validation" / "outline_validation_report.json"),
            "validated_building_outline": str(root / "validated_outline" / "validated_building_outline.gpkg"),
            "roof_structure_prior": str(root / "processed" / "roof_structure_prior.gpkg"),
            "roof_structure_prior_json": str(root / "processed" / "roof_structure_prior.json"),
            "roof_structure_prior_report": str(root / "validation" / "roof_structure_prior_report.json"),
            "roof_aspect_prior": str(root / "processed" / "roof_aspect_prior.gpkg"),
            "roof_aspect_prior_json": str(root / "processed" / "roof_aspect_prior.json"),
            "roof_aspect_prior_report": str(root / "validation" / "roof_aspect_prior_report.json"),
            "roof_aspect_preview": str(root / "validation" / "roof_aspect_preview.jpg"),
            "final_lod2_summary_json": str(root / "validation" / "final_lod2_summary.json"),
            "final_lod2_summary_md": str(root / "validation" / "final_lod2_summary.md"),
            "lod2_viewer_html": str(root / "validation" / "lod2_viewer.html"),
            "roof_review_targets_json": str(root / "validation" / "roof_review_targets.json"),
            "lod2_web_viewer_dir": str(root / "validation" / "lod2_web"),
            "lod2_web_index_html": str(root / "validation" / "lod2_web" / "index.html"),
            "lod2_folium_viewer_html": str(root / "validation" / "lod2_web" / "folium_viewer.html"),
            "lod2_cesium_viewer_html": str(root / "validation" / "lod2_web" / "cesium_viewer.html"),
            "lod2_web_buildings_geojson": str(root / "validation" / "lod2_web" / "buildings_4326.geojson"),
            "lod2_web_orthophoto_jpg": str(root / "validation" / "lod2_web" / "orthophoto_basemap.jpg"),
            "roofline_candidates": str(root / "processed" / "roofline_candidates.gpkg"),
            "roofline_candidates_all": str(root / "processed" / "roofline_candidates_all.gpkg"),
            "roofline_extraction_report": str(root / "validation" / "roofline_extraction_report.json"),
            "roofline_review": str(root / "validation" / "roofline_review.gpkg"),
            "roofline_review_report": str(root / "validation" / "roofline_review_report.json"),
            "roofline_preview": str(root / "validation" / "roofline_preview.jpg"),
            "roofline_debug_previews": str(root / "validation" / "roofline_debug_previews"),
            "roof_segmentation_manifest": str(root / "roof_segmentation" / "dataset_manifest.json"),
            "roof_segmentation_report": str(root / "validation" / "roof_segmentation_report.json"),
            "roof_segmentation_preview": str(root / "validation" / "roof_segmentation_preview.jpg"),
            "roof_segmentation_experiment_plan": str(root / "roof_segmentation" / "experiment_plan.json"),
            "roof_segmentation_experiment_report": str(root / "validation" / "roof_segmentation_experiment_report.json"),
            "roof_segmentation_training": str(root / "roof_segmentation" / "training"),
            "roof_segmentation_training_report": str(root / "validation" / "roof_segmentation_training_report.json"),
            "roof_segmentation_training_preview": str(root / "validation" / "roof_segmentation_training_preview.jpg"),
            "roof_segmentation_best_checkpoint": str(root / "roof_segmentation" / "training" / "{experiment_name}" / "best.pt"),
            "roof_segmentation_last_checkpoint": str(root / "roof_segmentation" / "training" / "{experiment_name}" / "last.pt"),
            "roofline_training": str(root / "roofline_training"),
            "roofline_training_manifest": str(root / "roofline_training" / "dataset_manifest.json"),
            "roofline_training_report": str(root / "validation" / "roofline_training_report.json"),
            "roofline_training_preview": str(root / "validation" / "roofline_training_preview.jpg"),
            "roofline_training_experiment_plan": str(root / "roofline_training" / "experiment_plan.json"),
            "roofline_training_experiment_report": str(root / "validation" / "roofline_training_experiment_report.json"),
            "roofline_training_root": str(root / "roofline_training" / "training"),
            "roofline_training_best_checkpoint": str(root / "roofline_training" / "training" / "{experiment_name}" / "best.pt"),
            "roofline_training_last_checkpoint": str(root / "roofline_training" / "training" / "{experiment_name}" / "last.pt"),
            "run_summary": str(root / "validation" / f"{run_id}_summary.json"),
            "roof_face_json": str(root / "processed" / "roof_faces.json"),
        }
    )
    values["paths"] = paths
    return PipelineConfig(project_root=config.project_root, values=values)


def _init_run(config: PipelineConfig, run_id: str) -> dict[str, object]:
    root = _run_root(config, run_id)
    for subdir in [
        "processed",
        "preprocessed",
        "aoi_overview",
        "label_tiles",
        "tiles",
        "yolo",
        "sam_masks",
        "polygons",
        "validated_outline",
        "roof_segmentation",
        "validation",
        "validation/logs",
        "validation/metadata",
    ]:
        ensure_directory(root / subdir)
    return {"status": "success", "run_id": run_id, "run_root": str(root)}


def _snapshot_config(config: PipelineConfig, run_id: str, config_path: Path) -> dict[str, object]:
    run_root = _run_root(config, run_id)
    snapshot_dir = run_root / "validation" / "config_snapshot"
    ensure_directory(snapshot_dir)
    for source in [config_path, config.project_root / "environment.yml", config.project_root / "README.md"]:
        if source.exists():
            shutil.copy2(source, snapshot_dir / source.name)
    payload = {
        "status": "success",
        "run_id": run_id,
        "snapshot_dir": str(snapshot_dir),
        "model": str(config.values["yolo"]["model"]),
    }
    write_json(run_root / "validation" / "snapshot_config_report.json", payload)
    return payload


def _load_optional_report(config: PipelineConfig, key: str) -> dict[str, object] | None:
    path = resolve_project_path(config, str(config.values["paths"][key]))
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Report must contain JSON object: {path}")
    return payload


def _load_report(config: PipelineConfig, key: str) -> dict[str, object]:
    path = resolve_project_path(config, str(config.values["paths"][key]))
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Report must contain JSON object: {path}")
    return payload


def _summarize_run(config: PipelineConfig, run_id: str, overwrite: bool) -> dict[str, object]:
    output_path = resolve_project_path(config, str(config.values["paths"]["run_summary"]))
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists. Re-run with --overwrite: {output_path}")
    detection = _load_report(config, "yolo_inference_report")
    sam = _load_report(config, "sam_segmentation_report")
    qc = _load_report(config, "sam_mask_qc_report")
    polygons = _load_report(config, "orthogonalization_report")
    outline = _load_report(config, "outline_validation_report")
    roof_prior = _load_optional_report(config, "roof_structure_prior_report")
    roof_aspect = _load_optional_report(config, "roof_aspect_prior_report")
    roof_segmentation = _load_optional_report(config, "roof_segmentation_report")
    roof_segmentation_experiments = _load_optional_report(config, "roof_segmentation_experiment_report")
    roof_segmentation_training = _load_optional_report(config, "roof_segmentation_training_report")
    roofline_training = _load_optional_report(config, "roofline_training_report")
    summary = {
        "run_id": run_id,
        "tile_count": int(detection["tile_count"]),
        "detection_object_count": int(detection["object_count"]),
        "sam_success_count": int(sam["mask_success_count"]),
        "sam_failed_count": int(sam["mask_failed_count"]),
        "qc_counts": {key: int(qc[key]) for key in ["A", "B", "C", "D"] if key in qc},
        "polygon_count": int(polygons["polygon_count"]),
        "valid_polygon_count": int(polygons["valid_polygon_count"]),
        "outline_object_count": int(outline["object_count"]),
        "accepted_outline_count": int(outline["status_counts"].get("accepted", 0)),
        "manual_review_count": int(outline["manual_review_count"]),
        "accepted_outline_percent": (
            int(outline["status_counts"].get("accepted", 0)) / max(1, int(outline["object_count"])) * 100.0
        ),
        "pipeline_passed": bool(
            int(sam["mask_success_count"]) > 0
            and int(polygons["valid_polygon_count"]) > 0
            and int(outline["status_counts"].get("accepted", 0)) > 0
        ),
    }
    if roof_prior is not None:
        summary.update(
            {
                "roof_prior_object_count": int(roof_prior.get("object_count", 0)),
                "roof_prior_high_confidence_count": int(roof_prior.get("high_confidence_count", 0)),
                "roof_prior_medium_confidence_count": int(roof_prior.get("medium_confidence_count", 0)),
                "roof_prior_low_confidence_count": int(roof_prior.get("low_confidence_count", 0)),
                "roof_prior_manual_review_count": int(roof_prior.get("manual_review_count", 0)),
            }
        )
    if roof_aspect is not None:
        summary.update(
            {
                "roof_aspect_object_count": int(roof_aspect.get("object_count", 0)),
                "roof_aspect_failed_count": int(roof_aspect.get("failed_count", 0)),
                "roof_aspect_manual_review_count": int(roof_aspect.get("manual_review_count", 0)),
            }
        )
    if roof_segmentation is not None:
        summary.update(
            {
                "roof_segmentation_sample_count": int(roof_segmentation.get("sample_count", 0)),
                "roof_segmentation_separator_pixel_count": int(roof_segmentation.get("separator_pixel_count", 0)),
                "roof_segmentation_roof_pixel_count": int(roof_segmentation.get("roof_pixel_count", 0)),
            }
        )
    if roof_segmentation_experiments is not None:
        summary.update(
            {
                "roof_segmentation_experiment_count": int(roof_segmentation_experiments.get("experiment_count", 0)),
                "roof_segmentation_baseline_count": int(roof_segmentation_experiments.get("baseline_count", 0)),
            }
        )
    if roof_segmentation_training is not None:
        summary.update(
            {
                "roof_segmentation_trained_count": int(roof_segmentation_training.get("trained_count", 0)),
                "roof_segmentation_skipped_count": int(roof_segmentation_training.get("skipped_count", 0)),
            }
        )
    if roofline_training is not None:
        summary.update(
            {
                "roofline_training_trained_count": int(roofline_training.get("trained_count", 0)),
                "roofline_training_skipped_count": int(roofline_training.get("skipped_count", 0)),
            }
        )
    write_json(output_path, summary)
    return summary


def _tile_object_ids(config: PipelineConfig) -> list[str]:
    tiles_dir = resolve_project_path(config, str(config.values["paths"]["tiles"]))
    return [path.stem for path in sorted(tiles_dir.glob("tile_*.json"))]


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    _load_env_file(config.project_root)

    if args.command == "init-run":
        if not args.run_id:
            raise ValueError("--run-id is required for init-run")
        result = _init_run(config, args.run_id)
        print(f"Run initialized: {result['run_root']}")
        return 0
    if args.command == "snapshot-config":
        if not args.run_id:
            raise ValueError("--run-id is required for snapshot-config")
        result = _snapshot_config(config, args.run_id, config_path)
        print(f"Config snapshot completed: {result['snapshot_dir']}")
        return 0

    if args.run_id:
        _init_run(config, args.run_id)
        config = _apply_run_paths(config, args.run_id)

    if args.command == "check-inputs":
        from src.preprocessing.check_inputs import run_input_check

        result = run_input_check(config, bool(args.overwrite))
        print("Input check completed.")
        print(f"Orthophoto found: {result.orthophoto}")
        print(f"LAS found: {result.las}")
        if result.aoi.exists():
            print(f"AOI found: {result.aoi}")
        else:
            print(f"AOI not found, continuing because it is optional: {result.aoi}")
        return 0

    if args.command == "clip-aoi":
        from src.preprocessing.clip_aoi import run_clip_aoi_stage

        report = run_clip_aoi_stage(config, bool(args.overwrite))
        print("AOI clip completed.")
        print(f"Orthophoto AOI: {report['orthophoto_aoi']}")
        print(f"LAS AOI: {report['las_aoi']}")
        print(f"Report: {report['clip_aoi_report']}")
        return 0

    if args.command == "terrain":
        from src.terrain.terrain_pipeline import run_terrain_stage

        report = run_terrain_stage(config, bool(args.overwrite))
        print("Terrain stage completed.")
        print(f"DTM: {report['output']['dtm']}")
        print(f"DSM: {report['output']['dsm']}")
        print(f"nDSM: {report['output']['ndsm']}")
        print(f"Report: {report['output']['report']}")
        return 0

    if args.command == "prepare-aoi-overview":
        from src.vision.prepare_aoi_overview import run_prepare_aoi_overview_stage

        report = run_prepare_aoi_overview_stage(config, bool(args.overwrite))
        print("AOI overview completed.")
        print(f"Overview: {report['orthophoto_aoi_overview']}")
        print(f"Metadata: {report['orthophoto_aoi_overview_metadata']}")
        print(f"Report: {report['aoi_overview_report']}")
        return 0

    if args.command == "tile-orthophoto":
        from src.vision.tile_orthophoto import run_orthophoto_tiling_stage

        report = run_orthophoto_tiling_stage(config, bool(args.overwrite))
        print("Orthophoto tiling completed.")
        print(f"Tile count: {report['tile_count']}")
        print(f"Tile size: {report['tile_size_px']}")
        print(f"Overlap: {report['overlap_px']}")
        print(f"Tiles: {report['tiles_dir']}")
        return 0

    if args.command == "train-yolo-detection":
        from src.detection.train_yolo_detection import run_train_yolo_detection_stage

        report = run_train_yolo_detection_stage(config, bool(args.overwrite))
        print("YOLO training completed.")
        print(f"Best weights: {report['best_weights']}")
        print(f"Report: {report['report']}")
        return 0

    if args.command == "infer-yolo-detection":
        from src.detection.infer_yolo_detection import run_infer_yolo_detection_stage

        tile_ids = args.tiles if hasattr(args, "tiles") and args.tiles else None
        report = run_infer_yolo_detection_stage(
            config,
            bool(args.overwrite),
            tile_ids,
            bool(getattr(args, "full_orthophoto", False)),
            bool(getattr(args, "sliced_full_orthophoto", False)),
        )
        print("YOLO inference completed.")
        print(f"Objects: {report['object_count']}")
        print(f"Report: {report['report']}")
        print(f"Preview: {report['detection_preview']}")
        return 0

    if args.command == "sam-segment":
        from src.vision.sam_segmentation import run_sam_segmentation_stage

        object_ids = args.objects if args.objects else None
        report = run_sam_segmentation_stage(config, object_ids, bool(args.overwrite), False)
        print("SAM segmentation completed.")
        print(f"Requested objects: {report['object_count_requested']}")
        print(f"Mask success: {report['mask_success_count']}")
        print(f"Mask failed: {report['mask_failed_count']}")
        print(f"Report: {report['outputs']['report']}")
        print(f"Overlay preview: {report['outputs']['overlay_preview']}")
        return 0

    if args.command == "qc-sam-masks":
        from src.vision.qc_sam_masks import run_sam_mask_qc_stage

        report = run_sam_mask_qc_stage(config, bool(args.overwrite))
        print("SAM mask QC completed.")
        print(f"Masks: {report['mask_count']}")
        print(f"A: {report['A']} B: {report['B']} C: {report['C']} D: {report['D']}")
        print(f"Report: {report['sam_mask_qc_report']}")
        print(f"Preview: {report['sam_mask_qc_preview']}")
        return 0

    if args.command == "polygonize-outline":
        from src.outline.polygonize_mask import run_polygonize_outline_stage

        report = run_polygonize_outline_stage(config, args.objects, bool(args.overwrite), bool(args.qc_passed_masks_only), bool(args.from_sam_report))
        print("Polygonize outline completed.")
        print(f"Requested objects: {report['object_count_requested']}")
        print(f"Polygon success: {report['polygon_success_count']}")
        print(f"Polygon failed: {report['polygon_failed_count']}")
        print(f"Raw polygon: {report['raw_building_polygon']}")
        print(f"Report: {report['polygonize_report']}")
        return 0

    if args.command == "simplify-outline":
        from src.outline.simplify_outline import run_simplify_outline_stage

        report = run_simplify_outline_stage(config, bool(args.overwrite))
        print("Simplify outline completed.")
        print(f"Polygons: {report['polygon_count']}")
        print(f"Manual review: {report['manual_review_count']}")
        print(f"Report: {report['simplification_report']}")
        print(f"Simplified outline: {report['simplified_building_outline']}")
        return 0

    if args.command == "orthogonalize-outline":
        from src.outline.orthogonalize_outline import run_orthogonalize_outline_stage

        report = run_orthogonalize_outline_stage(config, bool(args.overwrite))
        print("Orthogonalize outline completed.")
        print(f"Polygon count: {report['polygon_count']}")
        print(f"Valid polygons: {report['valid_polygon_count']}")
        print(f"Invalid polygons: {report['invalid_polygon_count']}")
        print(f"Report: {report['orthogonalization_report']}")
        print(f"Final outline: {report['final_building_outline']}")
        return 0

    if args.command == "validate-outline":
        from src.outline.validate_with_ndsm import run_validate_outline_stage

        report = run_validate_outline_stage(config, bool(args.overwrite))
        print("Validate outline completed.")
        print(f"Objects: {report['object_count']}")
        print(f"Valid polygons: {report['valid_polygon_count']}")
        print(f"Invalid polygons: {report['invalid_polygon_count']}")
        print(f"Manual review: {report['manual_review_count']}")
        print(f"Report: {report['outline_validation_report']}")
        print(f"Validated outline: {report['validated_building_outline']}")
        return 0

    if args.command == "roof-structure-prior":
        from src.outline.roof_structure_prior import run_roof_structure_prior_stage

        report = run_roof_structure_prior_stage(config, bool(args.overwrite))
        print("Roof structure prior completed.")
        print(f"Objects: {report['object_count']}")
        print(f"High confidence: {report['high_confidence_count']}")
        print(f"Medium confidence: {report['medium_confidence_count']}")
        print(f"Low confidence: {report['low_confidence_count']}")
        print(f"Report: {report['roof_structure_prior_report']}")
        print(f"GeoPackage: {report['roof_structure_prior']}")
        return 0
    if args.command == "roof-aspect-prior":
        from src.outline.roof_aspect_prior import run_roof_aspect_prior_stage

        report = run_roof_aspect_prior_stage(config, bool(args.overwrite))
        print("Roof aspect prior completed.")
        print(f"Objects: {report['object_count']}")
        print(f"Failed: {report['failed_count']}")
        print(f"Manual review: {report['manual_review_count']}")
        print(f"Report: {report['roof_aspect_prior_report']}")
        print(f"GeoPackage: {report['roof_aspect_prior']}")
        print(f"Preview: {report['roof_aspect_preview']}")
        return 0

    if args.command == "extract-rooflines":
        from src.outline.roofline_extraction import run_extract_rooflines_stage

        report = run_extract_rooflines_stage(config, args.objects, bool(args.overwrite))
        print("Roofline extraction completed.")
        print(f"Selected buildings: {report['selected_building_count']}")
        print(f"Roofline candidates: {report['roofline_count']}")
        print(f"Buildings without rooflines: {report['building_without_roofline_count']}")
        print(f"Manual review: {report.get('manual_review_count', 0)}")
        print(f"Report: {report['roofline_extraction_report']}")
        print(f"Review: {report['roofline_review']}")
        print(f"GeoPackage: {report['roofline_candidates']}")
        print(f"Preview: {report['roofline_preview']}")
        print(f"Debug previews: {report['roofline_debug_previews']}")
        return 0

    if args.command == "prepare-roof-segmentation-dataset":
        from src.roof_segmentation.prepare_dataset import run_prepare_roof_segmentation_dataset_stage

        report = run_prepare_roof_segmentation_dataset_stage(config, args.objects, bool(args.overwrite))
        print("Roof segmentation dataset preparation completed.")
        print(f"Samples: {report['sample_count']}")
        print(f"Splits: {report['split_counts']}")
        print(f"Report: {report['roof_segmentation_report']}")
        print(f"Manifest: {report['roof_segmentation_manifest']}")
        print(f"Preview: {report['roof_segmentation_preview']}")
        return 0

    if args.command == "prepare-roof-segmentation-experiments":
        from src.roof_segmentation.prepare_experiments import run_prepare_roof_segmentation_experiments_stage

        experiment_names = args.experiment_names if getattr(args, "experiment_names", None) else None
        report = run_prepare_roof_segmentation_experiments_stage(config, experiment_names, bool(args.overwrite))
        print("Roof segmentation experiment plan completed.")
        print(f"Experiments: {report['experiment_count']}")
        print(f"Baselines: {report['baseline_count']}")
        print(f"Report: {report['roof_segmentation_experiment_report']}")
        print(f"Plan: {report['roof_segmentation_experiment_plan']}")
        return 0

    if args.command == "train-roof-segmentation":
        from src.roof_segmentation.train import run_train_roof_segmentation_stage

        experiment_names = args.experiment_names if getattr(args, "experiment_names", None) else None
        report = run_train_roof_segmentation_stage(
            config,
            str(args.run_id) if args.run_id else "",
            experiment_names,
            bool(args.overwrite),
            int(args.epochs) if getattr(args, "epochs", None) is not None else None,
            int(args.image_size) if getattr(args, "image_size", None) is not None else None,
        )
        print("Roof segmentation training completed.")
        print(f"Trained: {report['trained_count']}")
        print(f"Skipped: {report['skipped_count']}")
        print(f"Report: {report['roof_segmentation_training_report']}")
        return 0
    if args.command == "prepare-roofline-training-dataset":
        from src.roofline_training import run_prepare_roofline_training_dataset_stage

        report = run_prepare_roofline_training_dataset_stage(config, args.objects, bool(args.overwrite))
        print("Roofline training dataset prepared.")
        print(f"Report: {report['roofline_training_report']}")
        print(f"Manifest: {report['roofline_training_manifest']}")
        print(f"Preview: {report['roofline_training_preview']}")
        return 0
    if args.command == "prepare-roofline-training-experiments":
        from src.roofline_training import run_prepare_roofline_training_experiments_stage

        experiment_names = args.experiment_names if getattr(args, "experiment_names", None) else None
        report = run_prepare_roofline_training_experiments_stage(config, experiment_names, bool(args.overwrite))
        print("Roofline training experiments prepared.")
        print(f"Report: {report['roofline_training_experiment_report']}")
        print(f"Plan: {report['roofline_training_experiment_plan']}")
        return 0
    if args.command == "train-roofline-model":
        from src.roofline_training import run_train_roofline_model_stage

        experiment_names = args.experiment_names if getattr(args, "experiment_names", None) else None
        report = run_train_roofline_model_stage(
            config,
            str(args.run_id) if args.run_id else "",
            experiment_names,
            bool(args.overwrite),
            int(args.epochs) if getattr(args, "epochs", None) is not None else None,
            int(args.image_size) if getattr(args, "image_size", None) is not None else None,
        )
        print("Roofline model training completed.")
        print(f"Report: {report['roofline_training_report']}")
        return 0

    if args.command == "finalize-lod2-summary":
        if not args.run_id:
            raise ValueError("--run-id is required for finalize-lod2-summary")
        from src.reporting.final_lod2_summary import run_final_lod2_summary_stage

        report = run_final_lod2_summary_stage(config, str(args.run_id), bool(args.overwrite))
        print("Final LoD-2 summary completed.")
        print(f"Reviewed outlines: {report['scope']['reviewed_outline_count']}")
        print(f"nDSM-valid buildings: {report['scope']['ndsm_valid_building_count']}")
        print(f"Skipped outside nDSM: {report['scope']['skipped_outside_ndsm_count']}")
        print(f"JSON: {report['final_lod2_summary_json']}")
        print(f"Markdown: {report['final_lod2_summary_md']}")
        return 0

    if args.command == "build-lod2-viewer":
        if not args.run_id:
            raise ValueError("--run-id is required for build-lod2-viewer")
        from src.reporting.lod2_viewer import run_build_lod2_viewer_stage

        report = run_build_lod2_viewer_stage(config, str(args.run_id), bool(args.overwrite))
        print("LoD2 viewer completed.")
        print(f"Roof review targets: {report['roof_review_count']}")
        print(f"HTML: {report['lod2_viewer_html']}")
        return 0

    if args.command == "build-lod2-web-viewer":
        if not args.run_id:
            raise ValueError("--run-id is required for build-lod2-web-viewer")
        from src.reporting.lod2_web_viewer import run_build_lod2_web_viewer_stage

        report = run_build_lod2_web_viewer_stage(config, str(args.run_id), bool(args.overwrite))
        print("LoD2 web viewer completed.")
        print(f"Web dir: {report['lod2_web_viewer_dir']}")
        print(f"Index: {report['lod2_web_index_html']}")
        print(f"Folium: {report['lod2_folium_viewer_html']}")
        print(f"Cesium: {report['lod2_cesium_viewer_html']}")
        return 0

    if args.command == "reconstruct-roof-faces":
        if not args.run_id:
            raise ValueError("--run-id is required for reconstruct-roof-faces")
        from src.outline.roof_face_reconstructor import run_roof_face_reconstruction_stage

        building_ids = {str(item) for item in args.building_ids} if args.building_ids else None
        report = run_roof_face_reconstruction_stage(config, str(args.run_id), bool(args.overwrite), building_ids=building_ids)
        print("Roof face reconstruction completed.")
        print(f"Buildings reconstructed: {report['building_count']}")
        print(f"Buildings skipped (no rooflines): {report['building_skipped']}")
        print(f"Total faces: {report['total_face_count']}")
        print(f"Output: {report['roof_face_json']}")
        return 0

    if args.command == "summarize-run":
        if not args.run_id:
            raise ValueError("--run-id is required for summarize-run")
        report = _summarize_run(config, args.run_id, bool(args.overwrite))
        print("Run summary completed.")
        print(f"Run ID: {report['run_id']}")
        print(f"Tiles: {report['tile_count']}")
        print(f"Objects: {report['detection_object_count']}")
        print(f"Pipeline passed: {report['pipeline_passed']}")
        print(f"Summary: {config.values['paths']['run_summary']}")
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
