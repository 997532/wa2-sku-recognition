from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog, IMAGE_SUFFIXES
from .encoder import DinoV2Encoder, model_fingerprint
from .index_store import LoadedIndex
from .preprocess import preprocess_path


def evaluate_and_calibrate(
    catalog: Catalog,
    index: LoadedIndex,
    encoder: DinoV2Encoder,
    validation_dir: str | Path,
    unknown_dir: str | Path | None = None,
    batch_size: int = 16,
    target_precision: float = 0.98,
) -> dict[str, Any]:
    if not 0.0 < target_precision <= 1.0:
        raise ValueError("target_precision 必须在(0, 1]内")
    if index.meta.get("model_fingerprint") != model_fingerprint(encoder.model_source):
        raise RuntimeError("验证模型与索引模型不同")

    validation_root = _resolve(catalog.root, validation_dir)
    samples: list[tuple[Path, str | None]] = []
    for sku_id in catalog.skus:
        directory = validation_root / sku_id
        if directory.is_dir():
            samples.extend((path, sku_id) for path in _images(directory))
    unknown_root = _resolve(catalog.root, unknown_dir) if unknown_dir else None
    if unknown_root and unknown_root.is_dir():
        samples.extend((path, None) for path in _images(unknown_root))
    if not samples:
        raise RuntimeError("没有验证图片。请放入 validation_images/SKU_xxx/，再运行 evaluate")

    mode = index.meta.get("preprocess_mode")
    arrays: list[np.ndarray] = []
    valid_samples: list[tuple[Path, str | None]] = []
    unreadable: list[dict[str, str]] = []
    for path, label in samples:
        try:
            arrays.append(preprocess_path(path, mode=mode))
            valid_samples.append((path, label))
        except Exception as exc:
            unreadable.append({"path": str(path), "error": str(exc)})
    if not arrays:
        raise RuntimeError("所有验证图片均无法读取")
    queries = encoder.encode_arrays(arrays, batch_size=batch_size)

    sku_rows: dict[str, list[int]] = {}
    for row, record in enumerate(index.records):
        sku_rows.setdefault(record["sku_id"], []).append(row)
    indexed_skus = sorted(sku_rows)
    if len(indexed_skus) < 2:
        raise RuntimeError("至少需要两个有参考图的SKU才能评估Top1/Top2差值")

    rows: list[dict[str, Any]] = []
    for (path, label), query in zip(valid_samples, queries):
        ref_scores = index.embeddings @ query
        sku_scores = {
            sku_id: float(np.max(ref_scores[indices]))
            for sku_id, indices in sku_rows.items()
        }
        ranking = sorted(sku_scores.items(), key=lambda item: item[1], reverse=True)
        predicted, top1 = ranking[0]
        top2 = ranking[1][1]
        true_rank = None
        if label is not None and label in sku_scores:
            true_rank = next(i for i, (sku_id, _) in enumerate(ranking, start=1) if sku_id == label)
        rows.append(
            {
                "path": catalog.relative_display_path(path),
                "expected_sku": label,
                "predicted_sku": predicted,
                "correct": label is not None and predicted == label,
                "top1_score": top1,
                "top1_top2_margin": top1 - top2,
                "true_rank": true_rank,
            }
        )

    recommendation = recommend_thresholds(rows, target_precision=target_precision)
    known = [row for row in rows if row["expected_sku"] is not None]
    unknown = [row for row in rows if row["expected_sku"] is None]
    return {
        "validation_dir": str(validation_root),
        "unknown_dir": str(unknown_root) if unknown_root else None,
        "known_image_count": len(known),
        "unknown_image_count": len(unknown),
        "unreadable_images": unreadable,
        "top1_accuracy": _ratio(sum(row["true_rank"] == 1 for row in known), len(known)),
        "top5_accuracy": _ratio(sum(row["true_rank"] is not None and row["true_rank"] <= 5 for row in known), len(known)),
        "recommended": recommendation,
        "calibration_warning": (
            "没有未知商品验证图，当前阈值只能区分正确/错误Top1，不能充分验证UNKNOWN拒识。"
            if not unknown else None
        ),
        "samples": rows,
    }


def recommend_thresholds(rows: list[dict[str, Any]], target_precision: float = 0.98) -> dict[str, Any]:
    scores = np.asarray([row["top1_score"] for row in rows], dtype=np.float64)
    margins = np.asarray([row["top1_top2_margin"] for row in rows], dtype=np.float64)
    correct = np.asarray([bool(row["correct"]) for row in rows], dtype=bool)
    if len(rows) == 0 or not np.any(correct):
        raise RuntimeError("验证集中没有任何Top1正确样本，无法推荐阈值")

    score_candidates = np.unique(np.quantile(scores, np.linspace(0, 1, min(51, len(rows) + 1))))
    margin_candidates = np.unique(np.quantile(margins, np.linspace(0, 1, min(51, len(rows) + 1))))
    candidates: list[dict[str, Any]] = []
    for threshold in score_candidates:
        for margin in margin_candidates:
            accepted = (scores >= threshold) & (margins >= margin)
            accepted_count = int(np.sum(accepted))
            true_accepted = int(np.sum(accepted & correct))
            precision = true_accepted / accepted_count if accepted_count else 1.0
            recall = true_accepted / len(rows)
            candidates.append(
                {
                    "similarity_threshold": float(threshold),
                    "margin_threshold": float(margin),
                    "accepted": accepted_count,
                    "correct_accepted": true_accepted,
                    "precision": precision,
                    "recall": recall,
                }
            )
    meeting = [item for item in candidates if item["accepted"] and item["precision"] >= target_precision]
    if meeting:
        best = max(meeting, key=lambda item: (item["recall"], item["precision"], item["accepted"]))
        selection = "highest_recall_at_target_precision"
    else:
        def f1(item: dict[str, Any]) -> float:
            precision, recall = item["precision"], item["recall"]
            return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        best = max(candidates, key=lambda item: (f1(item), item["precision"], item["recall"]))
        selection = "best_f1_target_precision_not_reached"
    return {
        **{key: round(value, 6) if isinstance(value, float) else value for key, value in best.items()},
        "target_precision": target_precision,
        "selection": selection,
        "sample_count": len(rows),
        "ready_for_production": len(rows) >= 30 and best["accepted"] >= 10,
    }


def _images(directory: Path) -> list[Path]:
    return sorted(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _resolve(root: Path, value: str | Path | None) -> Path:
    path = Path(value or "").expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None
