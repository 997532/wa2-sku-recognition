from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .catalog import Catalog
from .encoder import DinoV2Encoder, model_fingerprint
from .geometric_verifier import SIFTVerifier
from .index_store import LoadedIndex
from .preprocess import load_rgb, preprocess_image
from .proposals import (
    Box,
    generate_proposals,
    non_max_suppression,
    suppress_overlapping_detections,
)


BOOTSTRAP_SIMILARITY_THRESHOLD = 0.50
BOOTSTRAP_MARGIN_THRESHOLD = 0.02


def detect_scene(
    image_path: str | Path,
    catalog: Catalog,
    index: LoadedIndex,
    encoder: DinoV2Encoder,
    proposal_mode: str = "auto",
    manual_boxes: Sequence[Box] | None = None,
    candidate_skus: Iterable[str] | None = None,
    similarity_threshold: float | None = None,
    margin_threshold: float | None = None,
    threshold_source: str = "provisional_bootstrap",
    similarity_threshold_source: str | None = None,
    margin_threshold_source: str | None = None,
    batch_size: int = 32,
    max_proposals: int = 384,
    max_detections: int = 50,
    allow_overlapping_boxes: bool = False,
    min_area_ratio: float = 0.003,
    max_area_ratio: float = 0.85,
    nms_iou: float = 0.60,
    nms_containment: float = 0.92,
    proposal_backend: dict[str, Any] | None = None,
    geometric_verification: bool = True,
    geometric_top_k: int = 5,
) -> tuple[dict[str, Any], Any]:
    if batch_size < 1:
        raise ValueError("batch_size 必须大于0")
    if max_detections < 1:
        raise ValueError("max_detections 必须大于0")
    if not 2 <= geometric_top_k <= 20:
        raise ValueError("geometric_top_k 必须在[2,20]内")
    if similarity_threshold is not None and not -1 <= similarity_threshold <= 1:
        raise ValueError("相似度阈值必须在[-1,1]内")
    if margin_threshold is not None and not 0 <= margin_threshold <= 2:
        raise ValueError("Top1/Top2差值阈值必须在[0,2]内")
    if index.meta.get("model_fingerprint") != model_fingerprint(encoder.model_source):
        raise RuntimeError("多目标查询模型与建索引模型不同；请重新建索引或使用原模型")
    if index.embeddings.shape[1] != encoder.dimension:
        raise RuntimeError("多目标查询模型的特征维度与索引不一致")
    score_global_source = similarity_threshold_source or threshold_source
    margin_global_source = margin_threshold_source or threshold_source

    image = load_rgb(image_path)
    candidate_set = None if candidate_skus is None else set(candidate_skus)
    if candidate_set is not None:
        unknown = sorted(candidate_set - set(catalog.skus))
        if unknown:
            raise ValueError(f"候选SKU不存在: {', '.join(unknown)}")
    threshold_scope = candidate_set or set(catalog.skus)
    bootstrap_thresholds_in_scope = bool(
        (
            similarity_threshold is None
            and any(catalog.skus[sku_id].similarity_threshold is None for sku_id in threshold_scope)
        )
        or (
            margin_threshold is None
            and any(catalog.skus[sku_id].margin_threshold is None for sku_id in threshold_scope)
        )
    )
    proposals = generate_proposals(
        image,
        mode=proposal_mode,
        manual_boxes=manual_boxes,
        max_proposals=max_proposals,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
    )
    duplicate_groups = _duplicate_reference_groups(index)
    if not proposals:
        warnings = _scene_warnings(
            bootstrap_thresholds_in_scope,
            duplicate_groups,
            proposal_mode,
            proposal_backend,
        )
        warnings.append("没有生成商品候选框；已输出原图和空检测结果。")
        return (
            {
                "schema_version": 1,
                "status": "NO_PROPOSALS",
                "query_image": str(Path(image_path).expanduser().resolve()),
                "image_size": {"width": image.width, "height": image.height},
                "proposal_mode": proposal_mode,
                "proposal_backend": proposal_backend,
                "proposal_count": 0,
                "proposal_count_by_source": {},
                "accepted_before_nms": 0,
                "detection_count": 0,
                "overlap_policy": (
                    "allow" if allow_overlapping_boxes else "strict_no_intersection"
                ),
                "overlap_suppressed_count": 0,
                "rejection_counts": {},
                "geometric_verification": {
                    "enabled": geometric_verification,
                    "method": "SIFT+Lowe ratio+RANSAC homography",
                    "attempted_ambiguous_proposals": 0,
                    "verified_candidate_crops": 0,
                    "verified_final_detections": 0,
                    "unavailable_error": None,
                },
                "class_summary": [],
                "detections": [],
                "candidate_skus": sorted(candidate_set) if candidate_set is not None else None,
                "indistinguishable_reference_groups": duplicate_groups,
                "warnings": warnings,
                "model_source": encoder.model_source,
                "device": encoder.device,
                "preprocess_version": index.meta.get("preprocess_version"),
            },
            image,
        )

    features: list[np.ndarray] = []
    preprocess_mode = index.meta.get("preprocess_mode")
    if preprocess_mode not in {"square-pad", "official-center-crop"}:
        raise RuntimeError("索引缺少有效预处理信息，请重新运行 build-index")
    for start in range(0, len(proposals), batch_size):
        current = proposals[start : start + batch_size]
        arrays = [
            preprocess_image(image.crop(box.crop_coordinates), mode=preprocess_mode)
            for box in current
        ]
        features.append(encoder.encode_arrays(arrays, batch_size=batch_size))
    query_features = np.concatenate(features, axis=0)
    similarities = query_features @ index.embeddings.T

    rows_by_sku: dict[str, list[int]] = defaultdict(list)
    for row, record in enumerate(index.records):
        sku_id = record["sku_id"]
        rows_by_sku[sku_id].append(row)
    sku_ids = sorted(rows_by_sku)
    if not sku_ids:
        raise RuntimeError("索引中没有任何SKU")
    if candidate_set is not None:
        missing_from_index = sorted(candidate_set - set(sku_ids))
        if missing_from_index:
            raise RuntimeError(f"候选SKU尚未建入索引: {', '.join(missing_from_index)}")

    sku_scores = np.empty((len(proposals), len(sku_ids)), dtype=np.float32)
    best_reference_rows = np.empty((len(proposals), len(sku_ids)), dtype=np.int32)
    for sku_column, sku_id in enumerate(sku_ids):
        rows = np.asarray(rows_by_sku[sku_id], dtype=np.int32)
        values = similarities[:, rows]
        local_best = np.argmax(values, axis=1)
        sku_scores[:, sku_column] = values[np.arange(len(proposals)), local_best]
        best_reference_rows[:, sku_column] = rows[local_best]

    accepted: list[dict[str, Any]] = []
    rejection_counts = Counter()
    image_area = image.width * image.height
    indistinguishable_by_sku = {
        sku_id: group
        for group in duplicate_groups
        for sku_id in group["sku_ids"]
    }
    sku_column_by_id = {sku_id: column for column, sku_id in enumerate(sku_ids)}
    verifier: SIFTVerifier | None = None
    geometric_attempts = 0
    geometric_verified = 0
    geometric_error: str | None = None
    for proposal_index, box in enumerate(proposals):
        ranking = np.argsort(sku_scores[proposal_index])[::-1]
        top1_column = int(ranking[0])
        top2_column = int(ranking[1]) if len(ranking) > 1 else None
        sku_id = sku_ids[top1_column]
        sku = catalog.skus[sku_id]
        score = float(sku_scores[proposal_index, top1_column])
        top2_score = float(sku_scores[proposal_index, top2_column]) if top2_column is not None else None
        margin = score - top2_score if top2_score is not None else 2.0
        if sku_id in indistinguishable_by_sku:
            rejection_counts["indistinguishable_reference_data"] += 1
            continue
        if candidate_set is not None and sku_id not in candidate_set:
            rejection_counts["outside_candidate_scope"] += 1
            continue
        score_limit, score_source = _resolve_limit(
            similarity_threshold,
            sku.similarity_threshold,
            BOOTSTRAP_SIMILARITY_THRESHOLD,
            score_global_source,
        )
        margin_limit, margin_source = _resolve_limit(
            margin_threshold,
            sku.margin_threshold,
            BOOTSTRAP_MARGIN_THRESHOLD,
            margin_global_source,
        )
        geometry: dict[str, Any] | None = None
        geometry_override = False
        if (
            geometric_verification
            and geometric_error is None
            and score >= score_limit
            and margin < margin_limit
            and len(ranking) > 1
        ):
            try:
                if verifier is None:
                    verifier = SIFTVerifier()
                candidates = []
                for column_value in ranking[:geometric_top_k]:
                    column = int(column_value)
                    reference_row = int(best_reference_rows[proposal_index, column])
                    reference_display = index.records[reference_row]["path"]
                    reference_path = Path(reference_display).expanduser()
                    if not reference_path.is_absolute():
                        reference_path = catalog.root / reference_path
                    candidates.append(
                        {
                            "sku_id": sku_ids[column],
                            "reference_display": reference_display,
                            "reference_path": str(reference_path),
                        }
                    )
                geometry = verifier.verify(
                    image.crop(box.crop_coordinates),
                    candidates,
                )
                geometric_attempts += 1
                chosen_sku_id = geometry.get("chosen_sku_id")
                if geometry.get("verified") and chosen_sku_id in sku_column_by_id:
                    geometric_verified += 1
                    geometry_override = True
                    top1_column = sku_column_by_id[chosen_sku_id]
                    top2_column = next(
                        (int(column) for column in ranking if int(column) != top1_column),
                        None,
                    )
                    sku_id = sku_ids[top1_column]
                    sku = catalog.skus[sku_id]
                    score = float(sku_scores[proposal_index, top1_column])
                    top2_score = (
                        float(sku_scores[proposal_index, top2_column])
                        if top2_column is not None
                        else None
                    )
                    margin = score - top2_score if top2_score is not None else 2.0
                    score_limit, score_source = _resolve_limit(
                        similarity_threshold,
                        sku.similarity_threshold,
                        BOOTSTRAP_SIMILARITY_THRESHOLD,
                        score_global_source,
                    )
                    margin_limit, margin_source = _resolve_limit(
                        margin_threshold,
                        sku.margin_threshold,
                        BOOTSTRAP_MARGIN_THRESHOLD,
                        margin_global_source,
                    )
            except Exception as exc:
                geometric_error = f"{type(exc).__name__}: {exc}"
                geometry_override = False

        # Never claim an exact SKU when its complete reference set is identical
        # to another SKU. This remains ambiguous even when candidate filtering
        # hides the competing class.
        if sku_id in indistinguishable_by_sku:
            rejection_counts["indistinguishable_reference_data"] += 1
            continue
        if candidate_set is not None and sku_id not in candidate_set:
            rejection_counts["outside_candidate_scope"] += 1
            continue
        if score < score_limit:
            rejection_counts["below_similarity_threshold"] += 1
            continue
        if margin < margin_limit and not geometry_override:
            rejection_counts["ambiguous_top1_top2"] += 1
            continue

        best_reference_row = int(best_reference_rows[proposal_index, top1_column])
        top2_id = sku_ids[top2_column] if top2_column is not None else None
        provisional = (
            score_source == "provisional_bootstrap"
            or margin_source == "provisional_bootstrap"
            or geometry_override
        )
        area_ratio = box.area / max(1, image_area)
        localization_bonus = {
            "sam3_text": 0.030,
            "manual": 0.025,
            "foreground": 0.020,
            "edge": 0.0,
            "grid": -0.005,
            "full_image": -0.030,
        }.get(box.source, 0.0)
        rank_score = (
            score
            + 0.25 * max(0.0, min(margin, 0.20))
            + 0.02 * box.objectness
            + (0.03 if geometry_override else 0.0)
            + localization_bonus
            - 0.025 * area_ratio
            - (0.03 if box.source == "full_image" and len(proposals) > 1 else 0.0)
        )
        result = sku.public_dict()
        result.update(
            bbox=box.as_list(),
            crop_bbox=box.crop_as_list(),
            score=score,
            top1_top2_margin=margin,
            top2_sku_id=top2_id,
            top2_name=catalog.skus[top2_id].name if top2_id else None,
            top2_score=top2_score,
            best_reference=index.records[best_reference_row]["path"],
            proposal_source=box.source,
            proposal_objectness=box.objectness,
            proposal_prompt=box.prompt,
            proposal_mask_area_ratio=box.mask_area_ratio,
            proposal_instance_id=box.instance_id,
            classification_method="dinov2+sift" if geometry_override else "dinov2",
            geometric_verification=geometry,
            similarity_threshold=score_limit,
            margin_threshold=margin_limit,
            threshold_source=score_source if score_source == margin_source else f"{score_source}+{margin_source}",
            status=(
                "GEOMETRIC_MATCH_REVIEW"
                if geometry_override
                else ("BOOTSTRAP_MATCH" if provisional else "MATCH")
            ),
            needs_human_review=provisional,
            _box=box,
            _rank_score=rank_score,
        )
        accepted.append(result)

    local_accepted = [item for item in accepted if item["_box"].source != "full_image"]
    if local_accepted:
        suppressed_full_images = len(accepted) - len(local_accepted)
        if suppressed_full_images:
            rejection_counts["full_image_fallback_suppressed"] += suppressed_full_images
        accepted = local_accepted
    before_nms = len(accepted)
    deduplicated = non_max_suppression(
        accepted,
        iou_threshold=nms_iou,
        containment_threshold=nms_containment,
        max_detections=max(1, len(accepted)),
    )
    duplicate_suppressed = before_nms - len(deduplicated)
    if allow_overlapping_boxes:
        non_overlapping = deduplicated
        overlap_suppressed = 0
    else:
        non_overlapping = suppress_overlapping_detections(deduplicated)
        overlap_suppressed = len(deduplicated) - len(non_overlapping)
    max_detection_suppressed = max(0, len(non_overlapping) - max_detections)
    kept = non_overlapping[:max_detections]
    if duplicate_suppressed:
        rejection_counts["duplicate_box_suppressed"] += duplicate_suppressed
    if overlap_suppressed:
        rejection_counts["overlapping_box_suppressed"] += overlap_suppressed
    if max_detection_suppressed:
        rejection_counts["max_detections_limit"] += max_detection_suppressed
    detections: list[dict[str, Any]] = []
    for item in kept:
        item = dict(item)
        item.pop("_box", None)
        item.pop("_rank_score", None)
        for key in (
            "score",
            "top1_top2_margin",
            "top2_score",
            "proposal_objectness",
            "proposal_mask_area_ratio",
        ):
            if item.get(key) is not None:
                item[key] = round(float(item[key]), 6)
        detections.append(item)

    counts = Counter(item["sku_id"] for item in detections)
    class_summary = [
        {
            "sku_id": sku_id,
            "name": catalog.skus[sku_id].name,
            "instance_count": count,
        }
        for sku_id, count in sorted(counts.items())
    ]
    proposal_sources = Counter(box.source for box in proposals)
    final_geometric_verified = sum(
        item.get("classification_method") == "dinov2+sift"
        for item in detections
    )
    warnings = _scene_warnings(
        any(
            "provisional_bootstrap" in item.get("threshold_source", "")
            for item in detections
        )
        or (not detections and bootstrap_thresholds_in_scope),
        duplicate_groups,
        proposal_mode,
        proposal_backend,
    )
    if final_geometric_verified:
        warnings.append(
            f"{final_geometric_verified}个最终检测通过包装纹理几何校验消除了DINOv2歧义；该规则尚需现场验证，结果仍标待复核。"
        )
    provisional_results = any(item["needs_human_review"] for item in detections)

    report: dict[str, Any] = {
        "schema_version": 1,
        "status": (
            "PROVISIONAL_RESULTS"
            if detections and provisional_results
            else ("OK" if detections else "NO_CONFIDENT_DETECTION")
        ),
        "query_image": str(Path(image_path).expanduser().resolve()),
        "image_size": {"width": image.width, "height": image.height},
        "proposal_mode": proposal_mode,
        "proposal_backend": proposal_backend,
        "proposal_count": len(proposals),
        "proposal_count_by_source": dict(sorted(proposal_sources.items())),
        "accepted_before_nms": before_nms,
        "detection_count": len(detections),
        "overlap_policy": (
            "allow" if allow_overlapping_boxes else "strict_no_intersection"
        ),
        "overlap_suppressed_count": overlap_suppressed,
        "rejection_counts": dict(rejection_counts),
        "geometric_verification": {
            "enabled": geometric_verification,
            "method": "SIFT+Lowe ratio+RANSAC homography",
            "attempted_ambiguous_proposals": geometric_attempts,
            "verified_candidate_crops": geometric_verified,
            "verified_final_detections": final_geometric_verified,
            "unavailable_error": geometric_error,
        },
        "class_summary": class_summary,
        "detections": detections,
        "candidate_skus": sorted(candidate_set) if candidate_set is not None else None,
        "indistinguishable_reference_groups": duplicate_groups,
        "warnings": warnings,
        "model_source": encoder.model_source,
        "device": encoder.device,
        "preprocess_version": index.meta.get("preprocess_version"),
    }
    return report, image


def _scene_warnings(
    bootstrap_thresholds_used: bool,
    duplicate_groups: list[dict[str, Any]],
    proposal_mode: str,
    proposal_backend: dict[str, Any] | None,
) -> list[str]:
    warnings: list[str] = []
    if bootstrap_thresholds_used:
        warnings.append("当前使用冷启动临时阈值，结果标为待复核；正式使用前必须用独立整图标定。")
    if duplicate_groups:
        warnings.append("部分SKU共享完全相同的参考图；这些SKU会被强制拒识，补齐独立参考图后才能区分。")
    resolved = (proposal_backend or {}).get("resolved")
    uses_opencv = isinstance(resolved, str) and (
        resolved.startswith("opencv") or resolved == "hybrid_sam3_opencv"
    )
    if uses_opencv or (
        proposal_backend is None and proposal_mode != "manual"
    ):
        warnings.append("结果包含OpenCV轮廓/滑窗候选，在复杂货架上可能漏检或框偏移。")
    if resolved in {"sam3_video_text", "hybrid_sam3_opencv"}:
        warnings.append("SAM3只负责定位商品实例；最终名称仍按107个具体SKU的DINOv2相似度与差值阈值判定。")
    fallback_reason = (proposal_backend or {}).get("fallback_reason")
    if fallback_reason:
        warnings.append(f"SAM3不可用，本次已回退OpenCV: {fallback_reason}")
    return warnings


def _resolve_limit(
    global_value: float | None,
    sku_value: float | None,
    bootstrap_value: float,
    global_source: str,
) -> tuple[float, str]:
    if global_value is not None:
        return float(global_value), global_source
    if sku_value is not None:
        return float(sku_value), "sku_catalog"
    return bootstrap_value, "provisional_bootstrap"


def _duplicate_reference_groups(index: LoadedIndex) -> list[dict[str, Any]]:
    hashes_by_sku: dict[str, set[str]] = defaultdict(set)
    for record in index.records:
        hashes_by_sku[record["sku_id"]].add(record["sha256"])
    skus_by_complete_hash_set: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for sku_id, hashes in hashes_by_sku.items():
        skus_by_complete_hash_set[tuple(sorted(hashes))].append(sku_id)
    groups = []
    for hashes, sku_ids in sorted(skus_by_complete_hash_set.items()):
        if len(sku_ids) < 2:
            continue
        groups.append(
            {
                "sha256": hashes[0] if len(hashes) == 1 else None,
                "sha256s": list(hashes),
                "sku_ids": sorted(sku_ids),
            }
        )
    return groups
