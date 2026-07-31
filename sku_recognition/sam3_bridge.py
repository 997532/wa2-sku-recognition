from __future__ import annotations

import json
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .preprocess import load_rgb
from .proposals import Box, box_iou


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAM3_MODEL = Path(
    os.environ.get("SAM3_MODEL_PATH", PROJECT_ROOT / "models" / "sam3")
).expanduser()
DEFAULT_VENDOR_NAME = "transformers_5_13_1"


@dataclass(frozen=True)
class ProposalBatch:
    boxes: list[Box]
    metadata: dict[str, Any]


def dependency_paths(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]
    vendor = root / "vendor" / DEFAULT_VENDOR_NAME
    extra_paths = [
        Path(value).expanduser().resolve()
        for value in os.environ.get("SKU_EXTRA_PYTHONPATH", "").split(os.pathsep)
        if value and Path(value).expanduser().is_dir()
    ]
    return {
        "project_root": root,
        "vendor": vendor,
        "extra_paths": extra_paths,
    }


def sam3_runtime_report(
    model_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    model = Path(model_dir or DEFAULT_SAM3_MODEL).expanduser().resolve()
    paths = dependency_paths(project_root)
    vendor = paths["vendor"]
    extra_paths = paths["extra_paths"]
    assert isinstance(vendor, Path)
    assert isinstance(extra_paths, list)

    config_path = model / "config.json"
    weights_path = model / "model.safetensors"
    architecture = None
    model_type = None
    config_error = None
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            architectures = config.get("architectures")
            architecture = architectures[0] if isinstance(architectures, list) and architectures else None
            model_type = config.get("model_type")
        except (OSError, json.JSONDecodeError) as exc:
            config_error = str(exc)

    checks = {
        "model_config": config_path.is_file() and config_error is None,
        "model_weights": weights_path.is_file() and weights_path.stat().st_size > 1_000_000_000,
        "transformers_5_13_1": (vendor / "transformers-5.13.1.dist-info").is_dir(),
        "huggingface_hub_1_5_0": (vendor / "huggingface_hub-1.5.0.dist-info").is_dir(),
        "httpx": _module_available("httpx", extra_paths),
        "typer": _module_available("typer", extra_paths),
    }
    ready = all(checks.values()) and model_type == "sam3_video"
    report: dict[str, Any] = {
        "ready": ready,
        "model_dir": str(model),
        "architecture": architecture,
        "model_type": model_type,
        "weights_bytes": weights_path.stat().st_size if weights_path.is_file() else 0,
        "vendor_dir": str(vendor),
        "checks": checks,
    }
    if config_error:
        report["config_error"] = config_error
    if model_type and model_type != "sam3_video":
        report["error"] = f"当前代码需要 sam3_video 检查点，实际是 {model_type}"
    if not ready and "error" not in report:
        missing = [name for name, ok in checks.items() if not ok]
        report["error"] = "SAM3运行组件不完整: " + ", ".join(missing)
    return report


def generate_sam3_proposals(
    image_path: str | Path,
    model_dir: str | Path | None = None,
    prompts: Sequence[str] = ("product",),
    score_threshold: float = 0.25,
    device: str = "auto",
    dtype: str = "auto",
    max_proposals: int = 384,
    min_area_ratio: float = 0.003,
    max_area_ratio: float = 0.85,
    padding_ratio: float = 0.04,
    timeout_seconds: int = 900,
    project_root: str | Path | None = None,
) -> ProposalBatch:
    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"待检测图片不存在: {image}")
    cleaned_prompts = list(dict.fromkeys(item.strip() for item in prompts if item.strip()))
    if not cleaned_prompts:
        raise ValueError("至少需要一个非空SAM3文本提示词")
    if not 0 < score_threshold < 1:
        raise ValueError("SAM3候选分数阈值必须在(0,1)内")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("sam3_device 必须是 auto、cpu 或 cuda")
    if dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("sam3_dtype 必须是 auto、float16、bfloat16 或 float32")
    if max_proposals < 1:
        raise ValueError("max_proposals 必须大于0")
    if not 0 < min_area_ratio < max_area_ratio <= 1:
        raise ValueError("候选框面积比例必须满足 0 < min < max <= 1")
    if not 0 <= padding_ratio <= 0.25:
        raise ValueError("SAM3候选框外扩比例必须在[0,0.25]内")

    runtime = sam3_runtime_report(model_dir=model_dir, project_root=project_root)
    if not runtime["ready"]:
        raise RuntimeError(runtime.get("error", "SAM3运行时尚未就绪"))
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]
    model = Path(model_dir or DEFAULT_SAM3_MODEL).expanduser().resolve()
    # The main CLI is already running inside Isaac Python. Launch the exact
    # interpreter directly so a timeout terminates the model process itself;
    # killing the python.sh wrapper would otherwise leave an orphan on the GPU.
    runner = Path(os.environ.get("SAM3_PYTHON", sys.executable)).expanduser()
    if not runner.is_file():
        raise FileNotFoundError(f"SAM3 Python不存在: {runner}")

    descriptor, output_name = tempfile.mkstemp(prefix="sku_sam3_", suffix=".json", dir="/tmp")
    os.close(descriptor)
    output_path = Path(output_name)
    command = [
        str(runner),
        "-B",
        "-m",
        "sku_recognition.sam3_worker",
        "--image",
        str(image),
        "--output",
        str(output_path),
        "--model",
        str(model),
        "--score-threshold",
        str(score_threshold),
        "--device",
        device,
        "--dtype",
        dtype,
    ]
    for prompt in cleaned_prompts:
        command.extend(("--prompt", prompt))

    environment = os.environ.copy()
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )
    started = time.perf_counter()
    try:
        try:
            completed = subprocess.run(
                command,
                cwd=root,
                env=environment,
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"SAM3候选框生成超过{timeout_seconds}秒，已停止") from exc
        if completed.returncode:
            raise RuntimeError(f"SAM3候选框子进程失败，退出码 {completed.returncode}")
        result = _load_worker_result(output_path)
    finally:
        output_path.unlink(missing_ok=True)

    width, height = load_rgb(image).size
    reported_size = result.get("image_size")
    if reported_size != {"width": width, "height": height}:
        raise RuntimeError(
            f"SAM3子进程图片方向/尺寸不一致: worker={reported_size}, main={width}x{height}"
        )
    boxes, filtered = _boxes_from_worker_result(
        result,
        (width, height),
        max_proposals=max_proposals,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        padding_ratio=padding_ratio,
    )
    metadata = {
        "requested": "sam3",
        "resolved": "sam3_video_text",
        "model_source": str(model),
        "architecture": result.get("architecture"),
        "processor": result.get("processor"),
        "prompts": cleaned_prompts,
        "score_threshold": score_threshold,
        "device": result.get("device"),
        "dtype": result.get("dtype"),
        "image_size": result.get("model_input_size", 1008),
        "raw_count": len(result.get("proposals", [])),
        "filtered_count": len(boxes),
        "filtered_reasons": filtered,
        "fallback_used": False,
        "worker_inference_ms": result.get("inference_ms"),
        "total_worker_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    return ProposalBatch(boxes, metadata)


def _load_worker_result(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取SAM3子进程结果: {exc}") from exc
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise RuntimeError("SAM3子进程返回了不兼容的JSON")
    if result.get("status") not in {"OK", "NO_PROPOSALS"}:
        raise RuntimeError(f"SAM3子进程返回异常状态: {result.get('status')}")
    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        raise RuntimeError("SAM3子进程结果缺少 proposals 列表")
    if (result["status"] == "OK") != bool(proposals):
        raise RuntimeError(
            f"SAM3子进程状态与候选框数量矛盾: status={result['status']}, proposals={len(proposals)}"
        )
    return result


def _boxes_from_worker_result(
    result: dict[str, Any],
    image_size: tuple[int, int],
    max_proposals: int,
    min_area_ratio: float,
    max_area_ratio: float,
    padding_ratio: float,
) -> tuple[list[Box], dict[str, int]]:
    width, height = image_size
    image_area = max(1, width * height)
    candidates: list[Box] = []
    filtered = {"invalid_box": 0, "area_out_of_range": 0, "duplicate": 0}
    for item in result.get("proposals", []):
        if not isinstance(item, dict):
            filtered["invalid_box"] += 1
            continue
        value = item.get("bbox")
        if not isinstance(value, list) or len(value) != 4:
            filtered["invalid_box"] += 1
            continue
        try:
            x1, y1, x2, y2 = (float(part) for part in value)
            score = float(item["score"])
        except (KeyError, TypeError, ValueError):
            filtered["invalid_box"] += 1
            continue
        raw_x1 = max(0, math.floor(x1))
        raw_y1 = max(0, math.floor(y1))
        raw_x2 = min(width, math.ceil(x2))
        raw_y2 = min(height, math.ceil(y2))
        raw_area = max(0, raw_x2 - raw_x1) * max(0, raw_y2 - raw_y1)
        area_ratio = raw_area / image_area
        if raw_area <= 0:
            filtered["invalid_box"] += 1
            continue
        if not min_area_ratio <= area_ratio <= max_area_ratio:
            filtered["area_out_of_range"] += 1
            continue
        padding = round(max(raw_x2 - raw_x1, raw_y2 - raw_y1) * padding_ratio)
        crop_bbox = (
            max(0, raw_x1 - padding),
            max(0, raw_y1 - padding),
            min(width, raw_x2 + padding),
            min(height, raw_y2 + padding),
        )
        box = Box(
            raw_x1,
            raw_y1,
            raw_x2,
            raw_y2,
            source="sam3_text",
            objectness=max(0.0, min(1.0, score)),
            prompt=str(item.get("prompt")) if item.get("prompt") else None,
            mask_area_ratio=_optional_float(item.get("mask_area_ratio")),
            crop_bbox=crop_bbox,
            instance_id=_optional_instance_id(item.get("object_id")),
        )
        candidates.append(box)

    boxes: list[Box] = []
    for candidate in sorted(candidates, key=lambda item: (item.objectness, item.area), reverse=True):
        if any(
            _same_worker_instance(candidate, kept)
            for kept in boxes
        ):
            filtered["duplicate"] += 1
            continue
        boxes.append(candidate)
        if len(boxes) >= max_proposals:
            break
    return boxes, filtered


def _same_worker_instance(first: Box, second: Box) -> bool:
    if first.instance_id is not None and second.instance_id is not None:
        return first.instance_id == second.instance_id
    return box_iou(first, second) >= 0.90


def _optional_instance_id(value: Any) -> int | str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, str)):
        return value
    return None


def _optional_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _module_available(name: str, extra_paths: Sequence[Path]) -> bool:
    if importlib.util.find_spec(name) is not None:
        return True
    return any((path / name).is_dir() or (path / f"{name}.py").is_file() for path in extra_paths)
