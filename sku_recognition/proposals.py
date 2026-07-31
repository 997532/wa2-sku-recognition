from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    source: str = "unknown"
    objectness: float = 0.0
    prompt: str | None = None
    mask_area_ratio: float | None = None
    crop_bbox: tuple[int, int, int, int] | None = None
    instance_id: int | str | None = None

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def crop_coordinates(self) -> tuple[int, int, int, int]:
        return self.crop_bbox or (self.x1, self.y1, self.x2, self.y2)

    def crop_as_list(self) -> list[int]:
        return list(self.crop_coordinates)


def box_iou(first: Box, second: Box) -> float:
    intersection = _intersection(first, second)
    union = first.area + second.area - intersection
    return intersection / union if union > 0 else 0.0


def box_containment(first: Box, second: Box) -> float:
    smaller = min(first.area, second.area)
    return _intersection(first, second) / smaller if smaller > 0 else 0.0


def load_manual_boxes(path: str | Path, image_size: tuple[int, int]) -> list[Box]:
    json_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取候选框JSON {json_path}: {exc}") from exc
    if isinstance(raw, dict):
        raw = raw.get("boxes", raw.get("detections"))
    if not isinstance(raw, list):
        raise ValueError("候选框JSON必须是列表，或包含 boxes 列表")
    boxes: list[Box] = []
    for index, item in enumerate(raw):
        value = item.get("bbox") if isinstance(item, dict) else item
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError(f"第{index + 1}个候选框必须是 [x1,y1,x2,y2]")
        try:
            coordinates = tuple(int(round(float(part))) for part in value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第{index + 1}个候选框含有非数字坐标") from exc
        boxes.append(_validated_box(coordinates, image_size, source="manual", objectness=1.0))
    if not boxes:
        raise ValueError("候选框JSON中没有框")
    return boxes


def generate_proposals(
    image: Image.Image,
    mode: str = "auto",
    manual_boxes: Sequence[Box] | None = None,
    max_proposals: int = 384,
    min_area_ratio: float = 0.003,
    max_area_ratio: float = 0.85,
) -> list[Box]:
    if max_proposals < 1:
        raise ValueError("max_proposals 必须大于0")
    if not 0 < min_area_ratio < max_area_ratio <= 1:
        raise ValueError("候选框面积比例必须满足 0 < min < max <= 1")
    if mode not in {"auto", "contours", "grid", "manual"}:
        raise ValueError("proposal_mode 必须是 auto、contours、grid 或 manual")
    if mode == "manual":
        if manual_boxes is None:
            raise ValueError("manual模式必须提供 --boxes-json")
        return list(manual_boxes)[:max_proposals]

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    cv_image, scale = _resize_for_cv(rgb)
    foreground_mask = _foreground_mask(cv_image)
    candidates: list[Box] = []

    if mode in {"auto", "contours"}:
        candidates.extend(
            _component_proposals(
                foreground_mask,
                scale,
                (width, height),
                min_area_ratio,
                max_area_ratio,
            )
        )
        candidates.extend(
            _edge_proposals(
                cv_image,
                foreground_mask,
                scale,
                (width, height),
                min_area_ratio,
                max_area_ratio,
            )
        )
        # A full-image candidate preserves the existing single-product behavior.
        candidates.append(Box(0, 0, width, height, source="full_image", objectness=0.25))

    if mode in {"auto", "grid"}:
        candidates.extend(
            _grid_proposals(
                foreground_mask,
                scale,
                (width, height),
                min_area_ratio,
                max_area_ratio,
            )
        )
    if manual_boxes:
        candidates = list(manual_boxes) + candidates

    candidates = _deduplicate(candidates, identical_iou=0.92)
    priority = {"sam3_text": 6, "manual": 5, "foreground": 4, "edge": 3, "full_image": 2, "grid": 1}
    candidates.sort(
        key=lambda box: (
            priority.get(box.source, 0),
            box.objectness,
            -box.area,
        ),
        reverse=True,
    )
    return candidates[:max_proposals]


def non_max_suppression(
    detections: list[dict],
    iou_threshold: float = 0.60,
    containment_threshold: float = 0.92,
    max_detections: int = 50,
) -> list[dict]:
    if not 0 < iou_threshold <= 1 or not 0 < containment_threshold <= 1:
        raise ValueError("NMS阈值必须在(0,1]内")
    ranked = sorted(detections, key=lambda item: item["_rank_score"], reverse=True)
    kept: list[dict] = []
    for candidate in ranked:
        if any(
            _detections_are_duplicates(
                candidate,
                existing,
                iou_threshold,
                containment_threshold,
            )
            for existing in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= max_detections:
            break
    return kept


def suppress_overlapping_detections(detections: list[dict]) -> list[dict]:
    """Keep the best-scoring set whose visible bounding boxes do not intersect."""
    ranked = sorted(detections, key=lambda item: item["_rank_score"], reverse=True)
    kept: list[dict] = []
    for candidate in ranked:
        candidate_box: Box = candidate["_box"]
        if any(_boxes_intersect(candidate_box, existing["_box"]) for existing in kept):
            continue
        kept.append(candidate)
    return kept


def _boxes_intersect(first: Box, second: Box) -> bool:
    return (
        min(first.x2, second.x2) > max(first.x1, second.x1)
        and min(first.y2, second.y2) > max(first.y1, second.y1)
    )


def _detections_are_duplicates(
    candidate: dict,
    existing: dict,
    iou_threshold: float,
    containment_threshold: float,
) -> bool:
    first: Box = candidate["_box"]
    second: Box = existing["_box"]
    # A single SAM prompt assigns different object IDs to different mask
    # instances. Trust that identity even when rectangular boxes are nested.
    distinct_sam_instances = bool(
        first.source == second.source == "sam3_text"
        and first.prompt == second.prompt
        and first.instance_id is not None
        and second.instance_id is not None
        and first.instance_id != second.instance_id
    )
    if distinct_sam_instances:
        return False

    overlap = box_iou(first, second)
    containment = box_containment(first, second)
    same_sku = candidate.get("sku_id") == existing.get("sku_id")
    if same_sku:
        return overlap >= iou_threshold or containment >= containment_threshold
    # Different SKU labels are retained when one real product merely occludes
    # another. Only virtually identical boxes are treated as a label conflict.
    return overlap >= max(0.90, iou_threshold)


def _resize_for_cv(rgb: np.ndarray, max_side: int = 1280) -> tuple[np.ndarray, float]:
    import cv2

    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return rgb, scale
    resized = cv2.resize(
        rgb,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _foreground_mask(rgb: np.ndarray) -> np.ndarray:
    import cv2

    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    short_side = min(height, width)
    border_width = max(2, round(short_side * 0.04))
    border = np.concatenate(
        (
            lab[:border_width].reshape(-1, 3),
            lab[-border_width:].reshape(-1, 3),
            lab[:, :border_width].reshape(-1, 3),
            lab[:, -border_width:].reshape(-1, 3),
        ),
        axis=0,
    )
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_distance = np.linalg.norm(border - background, axis=1)
    # The lower bound rejects JPEG noise and faint shadows on otherwise plain
    # backgrounds. The upper bound prevents a textured/partly occluded border
    # from making the foreground threshold unusably high.
    threshold = min(40.0, max(18.0, float(np.percentile(border_distance, 90)) + 8.0))
    mask = (distance > threshold).astype(np.uint8) * 255
    open_size = max(3, round(short_side * 0.006))
    close_size = max(5, round(short_side * 0.020))
    if open_size % 2 == 0:
        open_size += 1
    if close_size % 2 == 0:
        close_size += 1
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return mask


def _component_proposals(
    mask: np.ndarray,
    scale: float,
    original_size: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> list[Box]:
    import cv2

    image_area = mask.shape[0] * mask.shape[1]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[Box] = []
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        ratio = area / image_area
        if not min_area_ratio <= ratio <= max_area_ratio:
            continue
        fill = area / max(1, width * height)
        boxes.append(
            _scaled_box(
                (x, y, x + width, y + height),
                scale,
                original_size,
                source="foreground",
                objectness=min(1.0, math.sqrt(fill)),
            )
        )
    return boxes


def _edge_proposals(
    rgb: np.ndarray,
    foreground_mask: np.ndarray,
    scale: float,
    original_size: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> list[Box]:
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(0, 0.60 * median)), int(min(255, 1.40 * median)))
    height, width = gray.shape
    image_area = height * width
    boxes: list[Box] = []
    for relative_kernel in (0.006, 0.014, 0.025):
        size = max(3, round(min(height, width) * relative_kernel))
        if size % 2 == 0:
            size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        connected = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        connected = cv2.dilate(connected, kernel, iterations=1)
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            box_area = box_width * box_height
            area_ratio = box_area / image_area
            aspect = box_width / max(1, box_height)
            if not min_area_ratio <= area_ratio <= max_area_ratio or not 0.08 <= aspect <= 12.0:
                continue
            region = foreground_mask[y : y + box_height, x : x + box_width]
            foreground_ratio = float(np.count_nonzero(region)) / max(1, box_area)
            boxes.append(
                _scaled_expanded_box(
                    (x, y, x + box_width, y + box_height),
                    scale,
                    original_size,
                    source="edge",
                    objectness=min(1.0, foreground_ratio + 0.15),
                )
            )
    return boxes


def _grid_proposals(
    foreground_mask: np.ndarray,
    scale: float,
    original_size: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> list[Box]:
    mask_height, mask_width = foreground_mask.shape
    image_area = mask_width * mask_height
    proposals: list[Box] = []
    for area_ratio in (0.025, 0.05, 0.10, 0.20, 0.35):
        if not min_area_ratio <= area_ratio <= max_area_ratio:
            continue
        base = math.sqrt(area_ratio * image_area)
        for aspect in (0.25, 0.5, 0.72, 1.0, 1.4, 2.0, 4.0):
            width = max(24, round(base * math.sqrt(aspect)))
            height = max(24, round(base / math.sqrt(aspect)))
            if width > mask_width or height > mask_height:
                continue
            x_positions = _window_positions(mask_width, width, 0.62)
            y_positions = _window_positions(mask_height, height, 0.62)
            for y in y_positions:
                for x in x_positions:
                    region = foreground_mask[y : y + height, x : x + width]
                    foreground_ratio = float(np.count_nonzero(region)) / max(1, width * height)
                    # Tight crops with a meaningful amount of non-background rank first.
                    objectness = max(0.0, 1.0 - abs(foreground_ratio - 0.65) / 0.65)
                    proposals.append(
                        _scaled_box(
                            (x, y, x + width, y + height),
                            scale,
                            original_size,
                            source="grid",
                            objectness=objectness,
                        )
                    )
    return proposals


def _window_positions(total: int, window: int, stride_fraction: float) -> list[int]:
    if window >= total:
        return [0]
    stride = max(12, round(window * stride_fraction))
    result = list(range(0, total - window + 1, stride))
    if result[-1] != total - window:
        result.append(total - window)
    return result


def _deduplicate(boxes: Iterable[Box], identical_iou: float) -> list[Box]:
    result: list[Box] = []
    for candidate in sorted(boxes, key=lambda box: (box.objectness, -box.area), reverse=True):
        if any(box_iou(candidate, existing) >= identical_iou for existing in result):
            continue
        result.append(candidate)
    return result


def _scaled_expanded_box(
    coordinates: tuple[int, int, int, int],
    scale: float,
    original_size: tuple[int, int],
    source: str,
    objectness: float,
) -> Box:
    x1, y1, x2, y2 = coordinates
    padding = round(max(x2 - x1, y2 - y1) * 0.035)
    return _scaled_box(
        (x1 - padding, y1 - padding, x2 + padding, y2 + padding),
        scale,
        original_size,
        source,
        objectness,
    )


def _scaled_box(
    coordinates: tuple[int, int, int, int],
    scale: float,
    original_size: tuple[int, int],
    source: str,
    objectness: float,
) -> Box:
    inverse = 1.0 / scale
    scaled = tuple(round(value * inverse) for value in coordinates)
    return _validated_box(scaled, original_size, source, objectness)


def _validated_box(
    coordinates: Sequence[int],
    image_size: tuple[int, int],
    source: str,
    objectness: float,
) -> Box:
    width, height = image_size
    x1, y1, x2, y2 = coordinates
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"无效候选框: {[x1, y1, x2, y2]}")
    return Box(x1, y1, x2, y2, source=source, objectness=float(objectness))


def _intersection(first: Box, second: Box) -> int:
    width = max(0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0, min(first.y2, second.y2) - max(first.y1, second.y1))
    return width * height
