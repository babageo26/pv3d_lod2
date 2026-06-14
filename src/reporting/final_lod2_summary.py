from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.config import PipelineConfig, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _path_from_config(config: PipelineConfig, key: str) -> Path:
    paths = config.values["paths"]
    return resolve_project_path(config, str(paths[key]))


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return read_json(path)


def _status_counts(report: dict[str, Any]) -> dict[str, int]:
    raw_counts = report.get("status_counts", {})
    if not isinstance(raw_counts, dict):
        return {}
    return {str(key): int(value) for key, value in raw_counts.items()}


def _object_count_from_aspect(roof_aspect: dict[str, Any] | None) -> int:
    if roof_aspect is None:
        return 0
    return int(roof_aspect.get("object_count", 0))


def _skipped_count_from_aspect(roof_aspect: dict[str, Any] | None) -> int:
    if roof_aspect is None:
        return 0
    return int(roof_aspect.get("skipped_outside_ndsm_count", 0))


def _make_summary(
    run_id: str,
    outline_report: dict[str, Any],
    roof_aspect_report: dict[str, Any] | None,
    roofline_training_report: dict[str, Any] | None,
    artifact_paths: dict[str, str],
) -> dict[str, Any]:
    outline_total = int(outline_report.get("object_count", 0))
    accepted_count = int(_status_counts(outline_report).get("accepted", 0))
    roof_aspect_count = _object_count_from_aspect(roof_aspect_report)
    skipped_outside_ndsm_count = _skipped_count_from_aspect(roof_aspect_report)
    roof_aspect_failed_count = int(roof_aspect_report.get("failed_count", 0)) if roof_aspect_report is not None else 0
    quality_flag_counts = roof_aspect_report.get("quality_flag_counts", {}) if roof_aspect_report is not None else {}
    ridge_direction_counts = roof_aspect_report.get("ridge_direction_counts", {}) if roof_aspect_report is not None else {}
    source_counts = roof_aspect_report.get("source_counts", {}) if roof_aspect_report is not None else {}
    roofline_sample_count = int(roofline_training_report.get("sample_count", 0)) if roofline_training_report is not None else 0
    summary = {
        "run_id": run_id,
        "status": "success" if roof_aspect_count > 0 and roof_aspect_failed_count == 0 else "needs_review",
        "scope": {
            "reviewed_outline_count": outline_total,
            "accepted_outline_count": accepted_count,
            "ndsm_valid_building_count": roof_aspect_count,
            "skipped_outside_ndsm_count": skipped_outside_ndsm_count,
            "ndsm_scope_percent_of_accepted": round((roof_aspect_count / max(1, accepted_count)) * 100.0, 2),
        },
        "roof_aspect_prior": {
            "object_count": roof_aspect_count,
            "failed_count": roof_aspect_failed_count,
            "manual_review_count": int(roof_aspect_report.get("manual_review_count", 0)) if roof_aspect_report is not None else 0,
            "quality_flag_counts": quality_flag_counts,
            "ridge_direction_counts": ridge_direction_counts,
            "source_counts": source_counts,
        },
        "roofline_training_kept_as_exploration": {
            "sample_count": roofline_sample_count,
            "note": "Kept as early roofline detection evidence, not used as the main downstream method.",
        },
        "decision": {
            "main_method": "nDSM aspect prior inside validated building outlines",
            "excluded_method": "LLM/VLM roof interpretation",
            "reason": "Only buildings with reliable nDSM support are used for the next LoD-2 step.",
        },
        "artifacts": artifact_paths,
    }
    return summary


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    scope = summary["scope"]
    aspect = summary["roof_aspect_prior"]
    artifacts = summary["artifacts"]
    lines = [
        f"# Final LoD-2 Working Summary: {summary['run_id']}",
        "",
        "## Scope",
        f"- Reviewed building outlines: {scope['reviewed_outline_count']}",
        f"- Accepted building outlines: {scope['accepted_outline_count']}",
        f"- Buildings with usable nDSM support: {scope['ndsm_valid_building_count']}",
        f"- Buildings skipped outside nDSM support: {scope['skipped_outside_ndsm_count']}",
        f"- nDSM-supported share of accepted outlines: {scope['ndsm_scope_percent_of_accepted']}%",
        "",
        "## Roof Aspect Prior",
        f"- Processed objects: {aspect['object_count']}",
        f"- Failed objects: {aspect['failed_count']}",
        f"- Manual-review objects: {aspect['manual_review_count']}",
        f"- Quality flags: {aspect['quality_flag_counts']}",
        f"- Ridge directions: {aspect['ridge_direction_counts']}",
        f"- Sources: {aspect['source_counts']}",
        "",
        "## Method Decision",
        f"- Main method: {summary['decision']['main_method']}",
        f"- Excluded method: {summary['decision']['excluded_method']}",
        f"- Reason: {summary['decision']['reason']}",
        "",
        "## Key Artifacts",
    ]
    for key, value in artifacts.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_final_lod2_summary_stage(config: PipelineConfig, run_id: str, overwrite: bool) -> dict[str, Any]:
    log_dir = _path_from_config(config, "logs")
    metadata_dir = _path_from_config(config, "metadata")
    logger = configure_stage_logger("finalize-lod2-summary", log_dir)
    outline_report_path = _path_from_config(config, "outline_validation_report")
    roof_aspect_report_path = _path_from_config(config, "roof_aspect_prior_report")
    roofline_training_report_path = _path_from_config(config, "roofline_training_report")
    output_json_path = _path_from_config(config, "final_lod2_summary_json")
    output_md_path = _path_from_config(config, "final_lod2_summary_md")
    for output_path in (output_json_path, output_md_path):
        refuse_overwrite(output_path, overwrite)
    if not outline_report_path.exists():
        raise FileNotFoundError(f"Missing outline validation report: {outline_report_path}")
    outline_report = read_json(outline_report_path)
    roof_aspect_report = _read_optional_json(roof_aspect_report_path)
    if roof_aspect_report is None:
        raise FileNotFoundError(f"Missing roof aspect report. Run roof-aspect-prior first: {roof_aspect_report_path}")
    roofline_training_report = _read_optional_json(roofline_training_report_path)
    artifact_paths = {
        "validated_building_outline": str(_path_from_config(config, "validated_building_outline")),
        "roof_aspect_prior_gpkg": str(_path_from_config(config, "roof_aspect_prior")),
        "roof_aspect_prior_json": str(_path_from_config(config, "roof_aspect_prior_json")),
        "roof_aspect_preview": str(_path_from_config(config, "roof_aspect_preview")),
        "outline_validation_report": str(outline_report_path),
        "roof_aspect_prior_report": str(roof_aspect_report_path),
    }
    summary = _make_summary(run_id, outline_report, roof_aspect_report, roofline_training_report, artifact_paths)
    write_json(output_json_path, summary)
    _write_markdown(output_md_path, summary)
    write_stage_metadata(
        metadata_dir,
        "finalize-lod2-summary",
        [str(outline_report_path), str(roof_aspect_report_path)],
        [str(output_json_path), str(output_md_path)],
        {"run_id": run_id},
        ["Summary is limited to buildings with valid nDSM support."],
    )
    logger.info("Final LoD-2 summary written", extra={"run_id": run_id, "output_json": str(output_json_path)})
    return {
        **summary,
        "final_lod2_summary_json": str(output_json_path),
        "final_lod2_summary_md": str(output_md_path),
    }
