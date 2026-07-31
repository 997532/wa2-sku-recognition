from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

def _bootstrap_vendor() -> None:
    project_root = Path(__file__).resolve().parents[1]
    vendor = project_root / "vendor" / "transformers_5_13_1"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    for value in os.environ.get("SKU_EXTRA_PYTHONPATH", "").split(os.pathsep):
        path = Path(value).expanduser()
        if value and path.is_dir():
            # Append so the main environment keeps priority for Torch and NumPy.
            sys.path.append(str(path.resolve()))


_bootstrap_vendor()

import torch  # noqa: E402
from transformers import Sam3VideoModel, Sam3VideoProcessor  # noqa: E402
from transformers.utils import is_kernels_available  # noqa: E402

from .preprocess import load_rgb  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="隔离加载SAM3并输出单图商品实例候选框")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_path = Path(args.image).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    prompts = list(dict.fromkeys(item.strip() for item in (args.prompt or ["product"]) if item.strip()))
    if not image_path.is_file():
        raise FileNotFoundError(f"图片不存在: {image_path}")
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"SAM3权重不存在: {model_path}")
    if not prompts:
        raise ValueError("至少需要一个非空提示词")

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    image = load_rgb(image_path)
    print(
        f"SAM3: 加载本地权重，device={device}, dtype={_dtype_name(dtype)}, "
        f"prompts={prompts}",
        file=sys.stderr,
        flush=True,
    )

    load_started = time.perf_counter()
    processor = Sam3VideoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model = Sam3VideoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    if not is_kernels_available():
        model.det_nms_thresh = 0.0
        print(
            "SAM3: kernels不可用，跳过无效的内部掩码NMS以避免显存峰值",
            file=sys.stderr,
            flush=True,
        )
    # The first streaming frame is gated by score_threshold_detection. Keep the
    # later-frame new-object threshold aligned in case this worker is extended.
    model.score_threshold_detection = float(args.score_threshold)
    model.new_det_thresh = float(args.score_threshold)
    load_ms = round((time.perf_counter() - load_started) * 1000, 1)

    inference_session = processor.init_video_session(
        inference_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=dtype,
        max_vision_features_cache_size=1,
    )
    inference_session = processor.add_text_prompt(
        inference_session=inference_session,
        text=prompts,
    )
    inputs = processor(
        images=image,
        device=device,
        return_tensors="pt",
    )
    frame = inputs.pixel_values[0].to(device=device, dtype=dtype)

    inference_started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(
            inference_session=inference_session,
            frame=frame,
            reverse=False,
        )
    processed = processor.postprocess_outputs(
        inference_session,
        outputs,
        original_sizes=inputs.original_sizes,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    inference_ms = round((time.perf_counter() - inference_started) * 1000, 1)

    object_ids = processed["object_ids"].detach().cpu().tolist()
    scores = processed["scores"].detach().float().cpu().tolist()
    masks = processed["masks"].detach().bool().cpu()
    prompt_by_object: dict[int, str] = {}
    for prompt, ids in processed.get("prompt_to_obj_ids", {}).items():
        for object_id in ids:
            prompt_by_object[int(object_id)] = str(prompt)

    proposals = []
    image_area = max(1, image.width * image.height)
    for object_id, score, mask in zip(object_ids, scores, masks):
        foreground = torch.nonzero(mask, as_tuple=False)
        if foreground.numel() == 0:
            continue
        y1 = max(0, int(foreground[:, 0].min().item()))
        x1 = max(0, int(foreground[:, 1].min().item()))
        y2 = min(image.height, int(foreground[:, 0].max().item()) + 1)
        x2 = min(image.width, int(foreground[:, 1].max().item()) + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        mask_area = int(mask.sum().item())
        proposals.append(
            {
                "bbox": [x1, y1, x2, y2],
                "score": round(float(score), 6),
                "prompt": prompt_by_object.get(int(object_id)),
                "object_id": int(object_id),
                "mask_area_ratio": round(float(mask_area) / image_area, 8),
            }
        )

    report = {
        "schema_version": 1,
        "status": "OK" if proposals else "NO_PROPOSALS",
        "image": str(image_path),
        "image_size": {"width": image.width, "height": image.height},
        "model_source": str(model_path),
        "architecture": type(model).__name__,
        "processor": type(processor).__name__,
        "device": device,
        "dtype": _dtype_name(dtype),
        "prompts": prompts,
        "score_threshold": float(args.score_threshold),
        "model_input_size": int(processor.target_size),
        "load_ms": load_ms,
        "inference_ms": inference_ms,
        "proposals": proposals,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"SAM3: 找到 {len(proposals)} 个实例，推理 {inference_ms / 1000:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    return 0


def _resolve_device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了SAM3 CUDA，但当前PyTorch看不到GPU")
    return value


def _resolve_dtype(value: str, device: str) -> torch.dtype:
    if value == "auto":
        if device == "cpu":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    result = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[value]
    if device == "cpu" and result != torch.float32:
        raise ValueError("SAM3在CPU上请使用 float32")
    return result


def _dtype_name(value: torch.dtype) -> str:
    return str(value).removeprefix("torch.")


if __name__ == "__main__":
    raise SystemExit(main())
