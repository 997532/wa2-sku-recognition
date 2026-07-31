from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = (
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"),
    Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
)


def save_annotated_image(image: Image.Image, report: dict[str, Any], output_path: str | Path) -> Path:
    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("标注图输出扩展名必须是 .jpg、.jpeg、.png 或 .webp")
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    compact = report.get("annotation_style") == "compact"
    font_size = (
        max(12, min(28, round(min(canvas.size) * 0.020)))
        if compact
        else max(16, min(36, round(min(canvas.size) * 0.026)))
    )
    font = _font(font_size)
    line_width = max(2, round(min(canvas.size) / 300))
    occupied_labels: list[tuple[int, int, int, int]] = []

    for detection in report.get("detections", []):
        x1, y1, x2, y2 = detection["bbox"]
        provisional = bool(detection.get("needs_human_review"))
        color = (255, 145, 0) if provisional else _sku_color(detection["sku_id"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        if compact:
            label = "{} {}".format(detection["sku_id"], detection["name"])
        else:
            suffix = " 待复核" if provisional else ""
            label = "{} {} {:.3f}{}".format(
                detection["sku_id"], detection["name"], detection["score"], suffix
            )
        text_box = draw.textbbox((0, 0), label, font=font, stroke_width=0)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        label_width = text_width + 8
        label_height = text_height + 8
        label_x, label_y = _place_label(
            x1,
            y1,
            x2,
            y2,
            label_width,
            label_height,
            canvas.size,
            occupied_labels,
        )
        label_rect = (label_x, label_y, label_x + label_width, label_y + label_height)
        occupied_labels.append(label_rect)
        background = (20, 20, 20)
        draw.rectangle(
            label_rect,
            fill=background,
            outline=color,
            width=1,
        )
        draw.text((label_x + 4, label_y + 2), label, font=font, fill=(255, 255, 255))

    output.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"quality": 95} if output.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
    canvas.save(output, **save_kwargs)
    return output


def _place_label(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label_width: int,
    label_height: int,
    canvas_size: tuple[int, int],
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    canvas_width, canvas_height = canvas_size
    max_x = max(0, canvas_width - label_width)
    max_y = max(0, canvas_height - label_height)
    x_candidates = list(
        dict.fromkeys(
            (
                max(0, min(x1, max_x)),
                max(0, min(x2 - label_width, max_x)),
            )
        )
    )
    y_candidates = [
        y1 - label_height - 2,
        y1 + 2,
        y2 + 2,
        y2 - label_height - 2,
    ]
    # Additional rows make adjacent products readable instead of painting all
    # labels over one another.
    for row in range(1, 8):
        y_candidates.extend((y1 + row * (label_height + 2), y1 - row * (label_height + 2)))
    for raw_y in y_candidates:
        y = max(0, min(raw_y, max_y))
        for x in x_candidates:
            rectangle = (x, y, x + label_width, y + label_height)
            if not any(_rectangles_overlap(rectangle, other) for other in occupied):
                return x, y
    return max(0, min(x1, max_x)), max(0, min(y1 + 2, max_y))


def _rectangles_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    return not (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


def _font(size: int) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _sku_color(sku_id: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(sku_id.encode("utf-8")).digest()
    return tuple(70 + value % 166 for value in digest[:3])
