from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .catalog import Catalog, CatalogError
from .annotate import save_annotated_image
from .encoder import DependencyError, DinoV2Encoder, discover_model
from .evaluation import evaluate_and_calibrate
from .index_store import build_index, load_index
from .preprocess import load_rgb
from .proposals import load_manual_boxes
from .recognizer import recognize
from .sam3_bridge import (
    DEFAULT_SAM3_MODEL,
    generate_sam3_proposals,
    sam3_runtime_report,
)
from .scene_recognizer import detect_scene


DEFAULT_CATALOG = "sku_catalog.yaml"
DEFAULT_INDEX = "dinov2_index"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m sku_recognition",
        description="用本地DINOv2参考图库识别商品SKU",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="检查目录、依赖、模型和GPU")
    doctor.add_argument("--catalog", default=DEFAULT_CATALOG)
    doctor.add_argument("--model")
    doctor.add_argument("--json", action="store_true")

    prepare = sub.add_parser("prepare", help="为目录中的全部SKU创建参考图和验证图文件夹")
    prepare.add_argument("--catalog", default=DEFAULT_CATALOG)
    prepare.add_argument("--validation-dir", default="validation_images")

    audit = sub.add_parser("audit", help="统计每个SKU的参考图完整度")
    audit.add_argument("--catalog", default=DEFAULT_CATALOG)
    audit.add_argument("--json", action="store_true")
    audit.add_argument("--strict", action="store_true", help="有缺图SKU时返回非零退出码")

    build = sub.add_parser("build-index", help="首次或增量生成DINOv2参考图库索引")
    build.add_argument("--catalog", default=DEFAULT_CATALOG)
    build.add_argument("--index-dir", default=DEFAULT_INDEX)
    build.add_argument("--model")
    build.add_argument("--device", default="auto")
    build.add_argument("--batch-size", type=int, default=16)
    build.add_argument("--preprocess", choices=["square-pad", "official-center-crop"], default="square-pad")
    build.add_argument("--full", action="store_true", help="不用旧索引缓存，全部重新提取")
    build.add_argument("--allow-download", action="store_true", help="允许Transformers联网下载模型")
    build.add_argument("--no-per-sku-files", action="store_true")
    build.add_argument("--json", action="store_true")

    query = sub.add_parser("query", help="输入一张商品照片，输出SKU候选和商品信息")
    query.add_argument("--image", required=True)
    query.add_argument("--catalog", default=DEFAULT_CATALOG)
    query.add_argument("--index-dir", default=DEFAULT_INDEX)
    query.add_argument("--model")
    query.add_argument("--device", default="auto")
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--crop", help="可选裁剪框: x1,y1,x2,y2")
    query.add_argument("--candidate-skus", help="可选候选范围，逗号分隔")
    query.add_argument("--threshold", type=float, help="经验证集标定后的相似度阈值")
    query.add_argument("--margin", type=float, help="经验证集标定后的Top1/Top2差值阈值")
    query.add_argument("--calibration", help="evaluate生成的JSON；命令行阈值优先")
    query.add_argument("--allow-download", action="store_true")
    query.add_argument("--output", help="另外保存JSON结果")

    evaluate = sub.add_parser("evaluate", help="用独立验证图评估准确率并推荐拒识阈值")
    evaluate.add_argument("--catalog", default=DEFAULT_CATALOG)
    evaluate.add_argument("--index-dir", default=DEFAULT_INDEX)
    evaluate.add_argument("--validation-dir", default="validation_images")
    evaluate.add_argument("--unknown-dir", help="可选：不属于107个SKU的商品照片目录")
    evaluate.add_argument("--model")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--batch-size", type=int, default=16)
    evaluate.add_argument("--target-precision", type=float, default=0.98)
    evaluate.add_argument("--allow-download", action="store_true")
    evaluate.add_argument("--output", default="calibration.json")

    detect = sub.add_parser("detect", help="在整张图片中框出可识别的全部SKU商品")
    detect.add_argument("--image", required=True)
    detect.add_argument("--output", required=True, help="带中文标注框的输出图片")
    detect.add_argument("--json-output", help="检测JSON；默认与输出图片同名")
    detect.add_argument("--catalog", default=DEFAULT_CATALOG)
    detect.add_argument("--index-dir", default=DEFAULT_INDEX)
    detect.add_argument("--model")
    detect.add_argument("--device", default="auto")
    detect.add_argument("--batch-size", type=int, default=32)
    detect.add_argument(
        "--proposal-mode",
        choices=["auto", "sam3", "hybrid", "opencv", "contours", "grid", "manual"],
        default="auto",
        help="auto优先SAM3；sam3效果/速度平衡；hybrid召回更高；contours最快",
    )
    detect.add_argument("--boxes-json", help="可选固定/手工ROI，格式为[[x1,y1,x2,y2], ...]")
    detect.add_argument("--sam3-model", default=str(DEFAULT_SAM3_MODEL))
    detect.add_argument(
        "--sam3-prompt",
        action="append",
        help="SAM3英文商品提示词，可重复；默认 product",
    )
    detect.add_argument("--sam3-score-threshold", type=float, default=0.25)
    detect.add_argument("--sam3-device", choices=["auto", "cuda", "cpu"], default="auto")
    detect.add_argument(
        "--sam3-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    detect.add_argument("--sam3-timeout", type=int, default=900)
    detect.add_argument("--candidate-skus", help="可选候选SKU范围，逗号分隔")
    detect.add_argument("--threshold", type=float, help="相似度阈值；未给时使用0.50冷启动值并标待复核")
    detect.add_argument("--margin", type=float, help="Top1/Top2差值阈值；未给时使用0.02冷启动值")
    detect.add_argument("--calibration", help="evaluate生成的JSON；命令行阈值优先")
    detect.add_argument("--max-proposals", type=int, default=384)
    detect.add_argument("--max-detections", type=int, default=50)
    detect.add_argument("--min-area-ratio", type=float, default=0.003)
    detect.add_argument("--max-area-ratio", type=float, default=0.85)
    detect.add_argument("--nms-iou", type=float, default=0.60)
    detect.add_argument("--nms-containment", type=float, default=0.92)
    detect.add_argument(
        "--allow-overlapping-boxes",
        action="store_true",
        help="允许最终标注框相交；默认严格保留互不重叠的最高分框",
    )
    detect.add_argument(
        "--no-geometric-verification",
        action="store_true",
        help="关闭歧义候选的SIFT包装纹理校验",
    )
    detect.add_argument("--geometric-top-k", type=int, default=5)
    detect.add_argument("--allow-download", action="store_true")

    locate = sub.add_parser("locate", help="输入图片和商品名称，只框出该SKU的全部实例")
    locate.add_argument("--image", required=True)
    locate.add_argument(
        "--product-name",
        "--name",
        dest="product_name",
        required=True,
        help="SKU商品名称、别名或编号",
    )
    locate.add_argument("--output", required=True, help="只标注目标商品的输出图片")
    locate.add_argument("--json-output", help="定位JSON；默认与输出图片同名")
    locate.add_argument("--catalog", default=DEFAULT_CATALOG)
    locate.add_argument("--index-dir", default=DEFAULT_INDEX)
    locate.add_argument("--model")
    locate.add_argument("--device", default="auto")
    locate.add_argument("--batch-size", type=int, default=32)
    locate.add_argument(
        "--proposal-mode",
        choices=["auto", "sam3", "hybrid", "opencv", "contours", "grid", "manual"],
        default="auto",
        help="auto优先SAM3；sam3效果/速度平衡；hybrid召回更高；contours最快",
    )
    locate.add_argument("--boxes-json", help="可选固定/手工ROI，格式为[[x1,y1,x2,y2], ...]")
    locate.add_argument("--sam3-model", default=str(DEFAULT_SAM3_MODEL))
    locate.add_argument(
        "--sam3-prompt",
        action="append",
        help="SAM3英文商品提示词，可重复；默认 product",
    )
    locate.add_argument("--sam3-score-threshold", type=float, default=0.25)
    locate.add_argument("--sam3-device", choices=["auto", "cuda", "cpu"], default="auto")
    locate.add_argument(
        "--sam3-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    locate.add_argument("--sam3-timeout", type=int, default=900)
    locate.add_argument("--threshold", type=float, help="目标SKU相似度阈值")
    locate.add_argument("--margin", type=float, help="目标SKU相对其他SKU的最小差值")
    locate.add_argument("--calibration", help="evaluate生成的JSON；命令行阈值优先")
    locate.add_argument("--max-proposals", type=int, default=384)
    locate.add_argument("--max-detections", type=int, default=50)
    locate.add_argument("--min-area-ratio", type=float, default=0.003)
    locate.add_argument("--max-area-ratio", type=float, default=0.85)
    locate.add_argument("--nms-iou", type=float, default=0.60)
    locate.add_argument("--nms-containment", type=float, default=0.92)
    locate.add_argument(
        "--no-geometric-verification",
        action="store_true",
        help="关闭歧义候选的SIFT包装纹理校验",
    )
    locate.add_argument("--geometric-top-k", type=int, default=5)
    locate.add_argument("--allow-download", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            report = doctor_report(args.catalog, args.model)
            _print_report(report, args.json)
            return 0 if report["ready_for_inference"] else 2
        if args.command == "prepare":
            catalog = Catalog.load(args.catalog)
            catalog.ensure_directories(args.validation_dir)
            print(f"已创建 {len(catalog.skus)} 个参考图目录和验证图目录。")
            return 0
        if args.command == "audit":
            report = Catalog.load(args.catalog).audit()
            _print_audit(report, args.json)
            return 2 if args.strict and report["skus_without_images"] else 0
        if args.command == "build-index":
            catalog = Catalog.load(args.catalog)
            model_source = discover_model(args.model)
            encoder = DinoV2Encoder(
                model_source,
                device=args.device,
                local_files_only=not args.allow_download,
            )
            report = build_index(
                catalog,
                encoder,
                args.index_dir,
                preprocess_mode=args.preprocess,
                batch_size=args.batch_size,
                incremental=not args.full,
                write_per_sku_features=not args.no_per_sku_files,
            )
            _print_report(report, args.json)
            return 0
        if args.command == "query":
            catalog = Catalog.load(args.catalog)
            index_dir = _resolve_from_catalog(catalog, args.index_dir)
            index = load_index(index_dir)
            model_source = discover_model(args.model or index.meta.get("model_source"))
            encoder = DinoV2Encoder(
                model_source,
                device=args.device,
                local_files_only=not args.allow_download,
            )
            calibrated_threshold, calibrated_margin = _load_calibration(args.calibration)
            query_threshold = args.threshold if args.threshold is not None else calibrated_threshold
            query_margin = args.margin if args.margin is not None else calibrated_margin
            result = recognize(
                args.image,
                catalog,
                index,
                encoder,
                top_k=args.top_k,
                crop=_parse_crop(args.crop),
                candidate_skus=_parse_candidates(args.candidate_skus),
                similarity_threshold=query_threshold,
                margin_threshold=query_margin,
                similarity_threshold_source=(
                    "command_line"
                    if args.threshold is not None
                    else ("calibration_file" if calibrated_threshold is not None else None)
                ),
                margin_threshold_source=(
                    "command_line"
                    if args.margin is not None
                    else ("calibration_file" if calibrated_margin is not None else None)
                ),
            )
            rendered = json.dumps(result, ensure_ascii=False, indent=2)
            print(rendered)
            if args.output:
                output = Path(args.output).expanduser()
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(rendered + "\n", encoding="utf-8")
            return 0
        if args.command == "evaluate":
            catalog = Catalog.load(args.catalog)
            index = load_index(_resolve_from_catalog(catalog, args.index_dir))
            model_source = discover_model(args.model or index.meta.get("model_source"))
            encoder = DinoV2Encoder(
                model_source,
                device=args.device,
                local_files_only=not args.allow_download,
            )
            result = evaluate_and_calibrate(
                catalog,
                index,
                encoder,
                args.validation_dir,
                unknown_dir=args.unknown_dir,
                batch_size=args.batch_size,
                target_precision=args.target_precision,
            )
            rendered = json.dumps(result, ensure_ascii=False, indent=2)
            print(rendered)
            output = _resolve_from_catalog(catalog, args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
            return 0
        if args.command in {"detect", "locate"}:
            _validate_detect_output_paths(args)
            catalog = Catalog.load(args.catalog)
            target_sku = (
                catalog.resolve_sku(args.product_name)
                if args.command == "locate"
                else None
            )
            index = load_index(_resolve_from_catalog(catalog, args.index_dir))
            model_source = discover_model(args.model or index.meta.get("model_source"))
            # Generate SAM3 proposals first in an isolated process. It exits and
            # releases its VRAM before DINOv2 is constructed below.
            resolved_proposal_mode, proposal_boxes, proposal_backend = _prepare_scene_proposals(args)
            encoder = DinoV2Encoder(
                model_source,
                device=args.device,
                local_files_only=not args.allow_download,
            )
            calibrated_threshold, calibrated_margin = _load_calibration(args.calibration)
            threshold = args.threshold if args.threshold is not None else calibrated_threshold
            margin = args.margin if args.margin is not None else calibrated_margin
            similarity_source = (
                "command_line"
                if args.threshold is not None
                else ("calibration_file" if calibrated_threshold is not None else "provisional_bootstrap")
            )
            margin_source = (
                "command_line"
                if args.margin is not None
                else ("calibration_file" if calibrated_margin is not None else "provisional_bootstrap")
            )
            report, image = detect_scene(
                args.image,
                catalog,
                index,
                encoder,
                proposal_mode=resolved_proposal_mode,
                manual_boxes=proposal_boxes,
                candidate_skus=(
                    [target_sku.sku_id]
                    if target_sku is not None
                    else _parse_candidates(args.candidate_skus)
                ),
                similarity_threshold=threshold,
                margin_threshold=margin,
                similarity_threshold_source=similarity_source,
                margin_threshold_source=margin_source,
                batch_size=args.batch_size,
                max_proposals=args.max_proposals,
                max_detections=args.max_detections,
                allow_overlapping_boxes=(
                    args.allow_overlapping_boxes
                    if args.command == "detect"
                    else True
                ),
                min_area_ratio=args.min_area_ratio,
                max_area_ratio=args.max_area_ratio,
                nms_iou=args.nms_iou,
                nms_containment=args.nms_containment,
                proposal_backend=proposal_backend,
                geometric_verification=not args.no_geometric_verification,
                geometric_top_k=args.geometric_top_k,
            )
            report["proposal_mode"] = args.proposal_mode
            report["proposal_mode_requested"] = args.proposal_mode
            report["proposal_mode_resolved"] = proposal_backend.get("resolved")
            report["candidate_ingest_mode"] = resolved_proposal_mode
            report["annotation_style"] = (
                "detailed" if args.command == "locate" else "compact"
            )
            if target_sku is not None:
                report["task"] = "locate_target_sku"
                report["target_query"] = args.product_name
                report["target_sku"] = target_sku.public_dict()
            annotated_path = save_annotated_image(image, report, args.output)
            json_path = Path(args.json_output).expanduser() if args.json_output else annotated_path.with_suffix(".json")
            json_path = json_path.resolve()
            report["annotated_image"] = str(annotated_path)
            report["json_output"] = str(json_path)
            rendered = json.dumps(report, ensure_ascii=False, indent=2)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0
        raise AssertionError(f"未处理命令: {args.command}")
    except (CatalogError, DependencyError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


def _prepare_scene_proposals(
    args: argparse.Namespace,
) -> tuple[str, list[Any] | None, dict[str, Any]]:
    image_size = load_rgb(args.image).size
    user_boxes = (
        load_manual_boxes(args.boxes_json, image_size)
        if args.boxes_json
        else None
    )
    requested = args.proposal_mode
    if requested == "manual":
        if user_boxes is None:
            raise ValueError("manual模式必须提供 --boxes-json")
        return "manual", user_boxes, {
            "requested": requested,
            "resolved": "manual",
            "raw_count": len(user_boxes),
            "filtered_count": len(user_boxes),
            "fallback_used": False,
        }
    if requested in {"opencv", "contours", "grid"}:
        resolved_mode = "auto" if requested == "opencv" else requested
        return resolved_mode, user_boxes, {
            "requested": requested,
            "resolved": f"opencv_{resolved_mode}",
            "fallback_used": False,
        }

    if args.sam3_timeout < 1:
        raise ValueError("--sam3-timeout 必须大于0")
    try:
        batch = generate_sam3_proposals(
            args.image,
            model_dir=args.sam3_model,
            prompts=args.sam3_prompt or ["product"],
            score_threshold=args.sam3_score_threshold,
            device=args.sam3_device,
            dtype=args.sam3_dtype,
            max_proposals=args.max_proposals,
            min_area_ratio=args.min_area_ratio,
            max_area_ratio=args.max_area_ratio,
            timeout_seconds=args.sam3_timeout,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        if requested != "auto":
            raise
        return "auto", user_boxes, {
            "requested": requested,
            "resolved": "opencv_fallback",
            "fallback_used": True,
            "fallback_reason": str(exc),
        }

    metadata = dict(batch.metadata)
    metadata["requested"] = requested
    sam_boxes = list(batch.boxes)
    combined = (list(user_boxes) if user_boxes else []) + sam_boxes
    if requested == "hybrid":
        metadata["resolved"] = "hybrid_sam3_opencv"
        return "auto", combined, metadata
    if requested == "auto" and not combined:
        metadata.update(
            resolved="opencv_fallback",
            fallback_used=True,
            fallback_reason="SAM3没有生成满足面积条件的商品框",
        )
        return "auto", user_boxes, metadata
    return "manual", combined, metadata


def _validate_detect_output_paths(args: argparse.Namespace) -> None:
    image_path = Path(args.image).expanduser().resolve()
    annotated_path = Path(args.output).expanduser().resolve()
    json_path = (
        Path(args.json_output).expanduser().resolve()
        if args.json_output
        else annotated_path.with_suffix(".json")
    )
    if annotated_path == json_path:
        raise ValueError("--output 与 --json-output 不能是同一个文件")
    if image_path in {annotated_path, json_path}:
        raise ValueError("输出路径不能覆盖输入图片")


def doctor_report(catalog_path: str, model_arg: str | None) -> dict[str, Any]:
    core_dependency_names = ("numpy", "PIL", "yaml", "torch", "transformers", "safetensors")
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in (*core_dependency_names, "cv2")
    }
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "dependencies": modules,
        "catalog": None,
        "model": None,
        "sam3": sam3_runtime_report(),
        "gpu": {"available": False, "name": None},
    }
    try:
        catalog = Catalog.load(catalog_path)
        report["catalog"] = {"ok": True, "path": str(catalog.path), "sku_count": len(catalog.skus)}
    except Exception as exc:
        report["catalog"] = {"ok": False, "error": str(exc)}
    try:
        source = discover_model(model_arg)
        model_path = Path(source)
        report["model"] = {
            "ok": model_path.is_dir() and (model_path / "config.json").is_file(),
            "source": source,
            "weights_present": model_path.is_dir() and any(model_path.glob("*.safetensors")),
        }
    except Exception as exc:
        report["model"] = {"ok": False, "error": str(exc)}
    if modules["torch"]:
        try:
            import torch

            report["gpu"]["available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                report["gpu"]["name"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            report["gpu"]["error"] = str(exc)
    report["ready_for_inference"] = bool(
        report["catalog"].get("ok")
        and report["model"].get("ok")
        and all(modules[name] for name in core_dependency_names)
    )
    report["ready_for_scene_detection"] = bool(
        report["ready_for_inference"]
        and (report["sam3"].get("ready") or modules.get("cv2"))
    )
    if not all(modules[name] for name in core_dependency_names):
        report["next_step"] = "python3 -m pip install -r requirements-dinov2.txt"
    return report


def _resolve_from_catalog(catalog: Catalog, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else catalog.root / path).resolve()


def _parse_crop(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    try:
        result = tuple(int(piece.strip()) for piece in value.split(","))
    except ValueError as exc:
        raise ValueError("--crop 格式必须是 x1,y1,x2,y2") from exc
    if len(result) != 4:
        raise ValueError("--crop 格式必须是 x1,y1,x2,y2")
    return result  # type: ignore[return-value]


def _parse_candidates(value: str | None) -> list[str] | None:
    if not value:
        return None
    result = [piece.strip() for piece in value.split(",") if piece.strip()]
    return result or None


def _load_calibration(value: str | None) -> tuple[float | None, float | None]:
    if not value:
        return None, None
    try:
        data = json.loads(Path(value).expanduser().read_text(encoding="utf-8"))
        recommended = data["recommended"]
        return float(recommended["similarity_threshold"]), float(recommended["margin_threshold"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取标定文件 {value}: {exc}") from exc


def _print_report(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    for key, value in report.items():
        if isinstance(value, (dict, list)):
            print(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        else:
            print(f"{key}: {value}")


def _print_audit(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        _print_report(report, True)
        return
    print(f"SKU总数: {report['sku_count']}")
    print(f"参考图总数: {report['image_count']}")
    print(f"已有参考图SKU: {report['skus_with_images']}")
    print(f"完全缺图SKU: {len(report['skus_without_images'])}")
    print(f"少于建议6张的SKU: {len(report['skus_below_recommended_minimum_6'])}")
    if report["skus_without_images"]:
        print("缺图列表: " + ", ".join(report["skus_without_images"]))


if __name__ == "__main__":
    raise SystemExit(main())
