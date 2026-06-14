# Final LoD-2 Working Summary: full_ortho_merged_v2

## Scope
- Reviewed building outlines: 87
- Accepted building outlines: 87
- Buildings with usable nDSM support: 87
- Buildings skipped outside nDSM support: 0
- nDSM-supported share of accepted outlines: 100.0%

## Roof Aspect Prior
- Processed objects: 87
- Failed objects: 0
- Manual-review objects: 82
- Quality flags: {'A': 7, 'B': 7, 'C': 61, 'D': 12}
- Ridge directions: {'east-west': 37, 'north-south': 32, 'northeast-southwest': 9, 'northwest-southeast': 9}
- Sources: {'geometry_fallback': 56, 'ndsm_aspect': 31}

## Method Decision
- Main method: nDSM aspect prior inside validated building outlines
- Excluded method: LLM/VLM roof interpretation
- Reason: Only buildings with reliable nDSM support are used for the next LoD-2 step.

## Report Sync
- Counts were synced to the current validated building outline after manual object deletion.

## Key Artifacts
- validated_building_outline: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\validated_outline\validated_building_outline.gpkg`
- roof_aspect_prior_gpkg: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\processed\roof_aspect_prior.gpkg`
- roof_aspect_prior_json: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\processed\roof_aspect_prior.json`
- roof_aspect_preview: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\validation\roof_aspect_preview.jpg`
- outline_validation_report: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\validation\outline_validation_report.json`
- roof_aspect_prior_report: `D:\pv3d\lod2_vlm_pipeline\data\runs\full_ortho_merged_v2\validation\roof_aspect_prior_report.json`
