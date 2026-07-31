from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .catalog import Catalog
from .encoder import DinoV2Encoder, model_fingerprint
from .index_store import LoadedIndex
from .preprocess import preprocess_path


def recognize(
    image_path: str | Path,
    catalog: Catalog,
    index: LoadedIndex,
    encoder: DinoV2Encoder,
    top_k: int = 5,
    crop: tuple[int, int, int, int] | None = None,
    candidate_skus: Iterable[str] | None = None,
    similarity_threshold: float | None = None,
    margin_threshold: float | None = None,
    similarity_threshold_source: str | None = None,
    margin_threshold_source: str | None = None,
) -> dict[str, Any]:
    if top_k < 1:
        raise ValueError("top_k 必须大于0")
    expected_fingerprint = index.meta.get("model_fingerprint")
    actual_fingerprint = model_fingerprint(encoder.model_source)
    if expected_fingerprint != actual_fingerprint:
        raise RuntimeError("查询模型与建索引模型不同；请使用相同模型，或重新运行 build-index")
    if index.embeddings.shape[1] != encoder.dimension:
        raise RuntimeError("查询模型的特征维度与索引不一致")

    preprocess_mode = index.meta.get("preprocess_mode")
    if preprocess_mode not in {"square-pad", "official-center-crop"}:
        raise RuntimeError("索引缺少有效预处理信息，请重新运行 build-index")
    query_array = preprocess_path(image_path, mode=preprocess_mode, crop=crop)
    query = encoder.encode_arrays([query_array], batch_size=1)[0]
    similarities = index.embeddings @ query

    candidates = None if candidate_skus is None else set(candidate_skus)
    if candidates is not None:
        unknown = sorted(candidates - set(catalog.skus))
        if unknown:
            raise ValueError(f"候选SKU不存在: {', '.join(unknown)}")

    grouped: dict[str, dict[str, Any]] = {}
    for row, (record, score) in enumerate(zip(index.records, similarities)):
        sku_id = record["sku_id"]
        current = grouped.get(sku_id)
        if current is None:
            grouped[sku_id] = {
                "score": float(score),
                "best_reference": record["path"],
                "reference_count": 1,
                "row": row,
            }
        else:
            current["reference_count"] += 1
            if score > current["score"]:
                current["score"] = float(score)
                current["best_reference"] = record["path"]
                current["row"] = row
    if not grouped:
        raise RuntimeError("索引中没有已建索引的参考图")
    if candidates is not None:
        missing_from_index = sorted(candidates - set(grouped))
        if missing_from_index:
            raise RuntimeError(f"候选SKU尚未建入索引: {', '.join(missing_from_index)}")

    ranked_pairs = sorted(grouped.items(), key=lambda item: item[1]["score"], reverse=True)
    ranked: list[dict[str, Any]] = []
    for sku_id, values in ranked_pairs[:top_k]:
        item = catalog.skus[sku_id].public_dict()
        item.update(
            score=round(values["score"], 6),
            best_reference=values["best_reference"],
            reference_count=values["reference_count"],
        )
        ranked.append(item)

    best_id, best_values = ranked_pairs[0]
    best_sku = catalog.skus[best_id]
    top1_score = float(best_values["score"])
    top2_score = float(ranked_pairs[1][1]["score"]) if len(ranked_pairs) > 1 else None
    margin = top1_score - top2_score if top2_score is not None else None
    threshold = similarity_threshold if similarity_threshold is not None else best_sku.similarity_threshold
    margin_limit = margin_threshold if margin_threshold is not None else best_sku.margin_threshold
    threshold_source = similarity_threshold_source or ("command_line" if similarity_threshold is not None else (
        "sku_catalog" if best_sku.similarity_threshold is not None else "unset"
    ))
    margin_source = margin_threshold_source or ("command_line" if margin_threshold is not None else (
        "sku_catalog" if best_sku.margin_threshold is not None else "unset"
    ))

    if candidates is not None and best_id not in candidates:
        status = "OUTSIDE_CANDIDATE_SCOPE"
        reason = "global_top1_not_in_candidate_scope"
    elif threshold is not None and top1_score < threshold:
        status = "UNKNOWN"
        reason = "top1_below_similarity_threshold"
    elif margin_limit is not None and margin is not None and margin < margin_limit:
        status = "AMBIGUOUS"
        reason = "top1_top2_margin_too_small"
    elif threshold is None or margin_limit is None:
        status = "UNCALIBRATED"
        reason = "thresholds_not_fully_calibrated"
    else:
        status = "MATCH"
        reason = "passed_similarity_and_margin_thresholds"

    best = next(item for item in ranked if item["sku_id"] == best_id)
    return {
        "status": status,
        "reason": reason,
        "query_image": str(Path(image_path).expanduser().resolve()),
        "crop": list(crop) if crop else None,
        "best": best,
        "top_k": ranked,
        "candidate_skus": sorted(candidates) if candidates is not None else None,
        "decision": {
            "similarity_threshold": threshold,
            "similarity_threshold_source": threshold_source,
            "top1_top2_margin": None if margin is None else round(margin, 6),
            "margin_threshold": margin_limit,
            "margin_threshold_source": margin_source,
            "needs_human_review": status != "MATCH",
        },
        "model_source": encoder.model_source,
        "device": encoder.device,
        "preprocess_version": index.meta.get("preprocess_version"),
    }
