from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from src.utils.config import PipelineConfig, resolve_project_path
from src.utils.io_utils import ensure_directory, read_json, refuse_overwrite, write_json
from src.utils.logging_utils import configure_stage_logger, write_stage_metadata


def _path_from_config(config: PipelineConfig, key: str) -> Path:
    paths = config.values["paths"]
    return resolve_project_path(config, str(paths[key]))


def _load_objects(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    objects = payload.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError(f"Invalid roof aspect JSON structure: {path}")
    return [item for item in objects if isinstance(item, dict)]


def _load_summary(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    return payload


def _review_rows(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [item for item in objects if bool(item.get("requires_manual_review")) or str(item.get("quality_flag", "")).upper() == "D"]
    rows.sort(key=lambda item: str(item.get("object_id", "")))
    return rows


def _html_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "<p>No roof objects currently require manual review.</p>"
    cells = []
    for row in rows:
        cells.append(
            "<tr>"
            f"<td>{escape(str(row.get('building_id', '')))}</td>"
            f"<td><code>{escape(str(row.get('object_id', '')))}</code></td>"
            f"<td>{escape(str(row.get('quality_flag', '')))}</td>"
            f"<td>{escape(str(row.get('ridge_direction', '')))}</td>"
            f"<td>{escape(str(round(float(row.get('dominant_aspect_deg', 0.0)), 1)))}</td>"
            f"<td>{escape(str(round(float(row.get('height_range_m', 0.0)), 2)))}</td>"
            f"<td>{escape(str(round(float(row.get('aspect_confidence', 0.0)), 2)))}</td>"
            "</tr>"
        )
    header = (
        "<table><thead><tr>"
        "<th>Building</th><th>Object</th><th>Flag</th><th>Ridge</th><th>Aspect deg</th><th>Height range m</th><th>Confidence</th>"
        "</tr></thead><tbody>"
    )
    return header + "".join(cells) + "</tbody></table>"


def _build_html(summary: dict[str, Any], review_rows: list[dict[str, Any]], preview_rel: str, outline_rel: str, roof_aspect_rel: str) -> str:
    scope = summary["scope"]
    aspect = summary["roof_aspect_prior"]
    review_count = len(review_rows)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LoD2 Viewer - {escape(str(summary['run_id']))}</title>
  <style>
    :root {{
      --bg: #0f141a;
      --panel: #161d24;
      --panel-2: #1c242d;
      --text: #eef3f8;
      --muted: #9fb0bf;
      --accent: #ffb347;
      --accent-2: #63d2ff;
      --danger: #ff6b6b;
      --border: #2b3845;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Segoe UI, Arial, sans-serif;
      background: linear-gradient(180deg, #10151b 0%, #0c1116 100%);
      color: var(--text);
    }}
    header {{
      padding: 24px 28px 12px;
      border-bottom: 1px solid var(--border);
      background: rgba(16, 21, 27, 0.92);
      position: sticky;
      top: 0;
      backdrop-filter: blur(10px);
      z-index: 10;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
    }}
    .sub {{
      color: var(--muted);
      font-size: 14px;
    }}
    main {{
      display: grid;
      grid-template-columns: minmax(0, 1.6fr) minmax(360px, 0.9fr);
      gap: 18px;
      padding: 18px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
      overflow: hidden;
    }}
    .card h2 {{
      margin: 0;
      padding: 16px 18px 10px;
      font-size: 18px;
    }}
    .card .body {{
      padding: 0 18px 18px;
    }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .metric {{
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
    }}
    .metric .label {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 5px;
    }}
    .metric .value {{
      font-size: 20px;
      font-weight: 700;
    }}
    .preview {{
      width: 100%;
      display: block;
      border-bottom: 1px solid var(--border);
    }}
    .pill {{
      display: inline-block;
      padding: 4px 9px;
      border-radius: 999px;
      background: rgba(99, 210, 255, 0.12);
      color: var(--accent-2);
      font-size: 12px;
      margin-right: 6px;
      margin-bottom: 6px;
    }}
    .pill.danger {{
      background: rgba(255, 107, 107, 0.14);
      color: var(--danger);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-top: 1px solid var(--border);
      padding: 9px 8px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      position: sticky;
      top: 82px;
      background: #1a222b;
      z-index: 2;
    }}
    code {{
      font-family: Consolas, monospace;
      color: #ffdca8;
    }}
    .note {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .links a {{
      color: var(--accent-2);
      text-decoration: none;
    }}
    .links a:hover {{
      text-decoration: underline;
    }}
    @media (max-width: 1100px) {{
      main {{ grid-template-columns: 1fr; }}
      th {{ top: 0; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>LoD2 Viewer - {escape(str(summary['run_id']))}</h1>
    <div class="sub">Focused on validated outlines with usable nDSM support. Roof review candidates are listed on the right.</div>
  </header>
  <main>
    <section class="card">
      <img class="preview" src="{escape(preview_rel)}" alt="LoD2 preview" />
      <h2>Working Summary</h2>
      <div class="body">
        <div class="summary-grid">
          <div class="metric"><div class="label">Reviewed outlines</div><div class="value">{scope['reviewed_outline_count']}</div></div>
          <div class="metric"><div class="label">Accepted outlines</div><div class="value">{scope['accepted_outline_count']}</div></div>
          <div class="metric"><div class="label">nDSM-valid buildings</div><div class="value">{scope['ndsm_valid_building_count']}</div></div>
          <div class="metric"><div class="label">Outside nDSM</div><div class="value">{scope['skipped_outside_ndsm_count']}</div></div>
          <div class="metric"><div class="label">Roof aspect objects</div><div class="value">{aspect['object_count']}</div></div>
          <div class="metric"><div class="label">Manual review</div><div class="value">{review_count}</div></div>
        </div>
        <p class="note" style="margin-top: 14px;">Main path: nDSM aspect prior inside validated building outlines. This view is the place to inspect roof candidates before manual correction.</p>
        <div class="links">
          <div><a href="{escape(roof_aspect_rel)}">Open roof aspect JSON</a></div>
          <div><a href="{escape(outline_rel)}">Open validated outline GPKG</a></div>
        </div>
      </div>
    </section>
    <section class="card">
      <h2>Roof Review Targets</h2>
      <div class="body">
        <div style="margin-bottom: 10px;">
          <span class="pill danger">manual review</span>
          <span class="pill">quality flag D</span>
        </div>
        {_html_table(review_rows)}
      </div>
    </section>
  </main>
</body>
</html>
"""


def run_build_lod2_viewer_stage(config: PipelineConfig, run_id: str, overwrite: bool) -> dict[str, Any]:
    log_dir = _path_from_config(config, "logs")
    metadata_dir = _path_from_config(config, "metadata")
    logger = configure_stage_logger("build-lod2-viewer", log_dir)
    summary_path = _path_from_config(config, "final_lod2_summary_json")
    roof_aspect_json_path = _path_from_config(config, "roof_aspect_prior_json")
    output_path = _path_from_config(config, "lod2_viewer_html")
    review_targets_path = _path_from_config(config, "roof_review_targets_json")
    refuse_overwrite(output_path, overwrite)
    refuse_overwrite(review_targets_path, overwrite)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing final summary file: {summary_path}")
    if not roof_aspect_json_path.exists():
        raise FileNotFoundError(f"Missing roof aspect JSON: {roof_aspect_json_path}")

    summary = _load_summary(summary_path)
    objects = _load_objects(roof_aspect_json_path)
    review_rows = _review_rows(objects)
    write_json(
        review_targets_path,
        {
            "run_id": run_id,
            "review_count": len(review_rows),
            "review_targets": [
                {
                    "building_id": row.get("building_id"),
                    "object_id": row.get("object_id"),
                    "quality_flag": row.get("quality_flag"),
                    "ridge_direction": row.get("ridge_direction"),
                    "dominant_aspect_deg": row.get("dominant_aspect_deg"),
                    "aspect_confidence": row.get("aspect_confidence"),
                    "height_range_m": row.get("height_range_m"),
                    "requires_manual_review": row.get("requires_manual_review"),
                    "source": row.get("source"),
                }
                for row in review_rows
            ],
        },
    )

    preview_rel = "roof_aspect_preview.jpg"
    outline_rel = "../validated_outline/validated_building_outline.gpkg"
    roof_aspect_rel = "../processed/roof_aspect_prior.json"
    html = _build_html(summary, review_rows, preview_rel, outline_rel, roof_aspect_rel)
    ensure_directory(output_path.parent)
    output_path.write_text(html, encoding="utf-8")
    write_stage_metadata(
        metadata_dir,
        "build-lod2-viewer",
        [str(summary_path), str(roof_aspect_json_path)],
        [str(output_path), str(review_targets_path)],
        {"run_id": run_id},
        ["Viewer focuses on roof review targets that require manual follow-up."],
    )
    logger.info("LoD2 viewer written", extra={"run_id": run_id, "output_html": str(output_path)})
    return {
        "lod2_viewer_html": str(output_path),
        "roof_review_count": len(review_rows),
        "roof_review_targets_json": str(review_targets_path),
        "preview_path": str(_path_from_config(config, "roof_aspect_preview")),
    }
