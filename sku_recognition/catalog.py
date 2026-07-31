from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class CatalogError(ValueError):
    """Raised when the SKU catalog is missing or malformed."""


@dataclass(frozen=True)
class SKU:
    sku_id: str
    name: str
    aliases: tuple[str, ...]
    brand: str | None
    spec_flavor: str | None
    package_type: str | None
    reference_images_dir: Path
    feature_file: Path
    similarity_threshold: float | None
    margin_threshold: float | None
    default_slots: tuple[str, ...]
    review_status: str | None

    def public_dict(self) -> dict[str, Any]:
        return {
            "sku_id": self.sku_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "brand": self.brand,
            "spec_flavor": self.spec_flavor,
            "package_type": self.package_type,
            "default_slots": list(self.default_slots),
            "review_status": self.review_status,
        }


class Catalog:
    def __init__(self, path: Path, metadata: dict[str, Any], skus: dict[str, SKU]):
        self.path = path.resolve()
        self.root = self.path.parent
        self.metadata = metadata
        self.skus = skus

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        catalog_path = Path(path).expanduser().resolve()
        if not catalog_path.is_file():
            raise CatalogError(f"SKU目录不存在: {catalog_path}")
        try:
            raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise CatalogError(f"无法读取SKU目录 {catalog_path}: {exc}") from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("skus"), dict):
            raise CatalogError("sku_catalog.yaml 顶层必须包含 skus 映射")

        skus: dict[str, SKU] = {}
        seen_names: dict[str, str] = {}
        for sku_id, value in raw["skus"].items():
            if not isinstance(sku_id, str) or not sku_id.strip():
                raise CatalogError(f"无效SKU编号: {sku_id!r}")
            if not isinstance(value, dict):
                raise CatalogError(f"{sku_id} 的内容必须是映射")
            name = value.get("name")
            if not isinstance(name, str) or not name.strip():
                raise CatalogError(f"{sku_id} 缺少商品名称")
            name = name.strip()
            if name in seen_names:
                raise CatalogError(f"商品名称重复: {name!r} 同时属于 {seen_names[name]} 和 {sku_id}")
            seen_names[name] = sku_id

            reference_dir = _resolve(catalog_path.parent, value.get("reference_images_dir"), f"reference_images/{sku_id}")
            feature_file = _resolve(catalog_path.parent, value.get("dinov2_feature_file"), f"dinov2_features/{sku_id}.npy")
            aliases = value.get("aliases") or []
            slots = value.get("default_slots") or []
            if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
                raise CatalogError(f"{sku_id}.aliases 必须是字符串列表")
            if not isinstance(slots, list) or not all(isinstance(x, str) for x in slots):
                raise CatalogError(f"{sku_id}.default_slots 必须是字符串列表")

            similarity = _optional_float(value.get("dinov2_similarity_threshold"), f"{sku_id}.dinov2_similarity_threshold")
            margin = _optional_float(value.get("dinov2_top1_top2_margin"), f"{sku_id}.dinov2_top1_top2_margin")
            if similarity is not None and not -1.0 <= similarity <= 1.0:
                raise CatalogError(f"{sku_id} 相似度阈值必须在[-1, 1]内")
            if margin is not None and not 0.0 <= margin <= 2.0:
                raise CatalogError(f"{sku_id} Top1/Top2差值阈值必须在[0, 2]内")

            skus[sku_id] = SKU(
                sku_id=sku_id,
                name=name,
                aliases=tuple(x.strip() for x in aliases if x.strip()),
                brand=_optional_text(value.get("brand")),
                spec_flavor=_optional_text(value.get("spec_flavor")),
                package_type=_optional_text(value.get("package_type")),
                reference_images_dir=reference_dir,
                feature_file=feature_file,
                similarity_threshold=similarity,
                margin_threshold=margin,
                default_slots=tuple(slots),
                review_status=_optional_text(value.get("review_status")),
            )

        if not skus:
            raise CatalogError("SKU目录为空")
        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        return cls(catalog_path, metadata, skus)

    def ensure_directories(self, validation_root: str | Path | None = None) -> None:
        for sku in self.skus.values():
            sku.reference_images_dir.mkdir(parents=True, exist_ok=True)
            sku.feature_file.parent.mkdir(parents=True, exist_ok=True)
        if validation_root is not None:
            base = Path(validation_root)
            if not base.is_absolute():
                base = self.root / base
            for sku_id in self.skus:
                (base / sku_id).mkdir(parents=True, exist_ok=True)

    def image_paths(self, sku_id: str) -> list[Path]:
        sku = self.skus[sku_id]
        if not sku.reference_images_dir.is_dir():
            return []
        return sorted(
            path.resolve()
            for path in sku.reference_images_dir.rglob("*")
            if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def resolve_sku(self, value: str) -> SKU:
        """Resolve a user-entered SKU ID, number, name, or alias."""
        if not isinstance(value, str) or not value.strip():
            raise CatalogError("商品名称或SKU编号不能为空")

        raw = value.strip()
        sku_id = _canonical_sku_id(raw)
        if sku_id is not None and sku_id in self.skus:
            return self.skus[sku_id]

        normalized = _normalize_lookup_text(raw)
        matches = [
            sku
            for sku in self.skus.values()
            if normalized
            in {
                _normalize_lookup_text(sku.name),
                *(_normalize_lookup_text(alias) for alias in sku.aliases),
            }
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            choices = ", ".join(f"{sku.sku_id} {sku.name}" for sku in matches)
            raise CatalogError(f"商品名称或别名不唯一，请改用SKU编号: {choices}")
        raise CatalogError(
            f"SKU目录中不存在商品 {raw!r}；请输入完整商品名称或SKU编号（例如 SKU_057）"
        )

    def iter_images(self) -> Iterable[tuple[SKU, Path]]:
        for sku in self.skus.values():
            for path in self.image_paths(sku.sku_id):
                yield sku, path

    def relative_display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path.resolve())

    def audit(self) -> dict[str, Any]:
        counts = {sku_id: len(self.image_paths(sku_id)) for sku_id in self.skus}
        missing = [sku_id for sku_id, count in counts.items() if count == 0]
        sparse = [sku_id for sku_id, count in counts.items() if 0 < count < 6]
        return {
            "catalog": str(self.path),
            "sku_count": len(self.skus),
            "image_count": sum(counts.values()),
            "skus_with_images": len(self.skus) - len(missing),
            "skus_without_images": missing,
            "skus_below_recommended_minimum_6": sparse,
            "image_count_by_sku": counts,
        }


def _resolve(root: Path, value: Any, default: str) -> Path:
    text = value if isinstance(value, str) and value.strip() else default
    path = Path(text).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_float(value: Any, field: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise CatalogError(f"{field} 必须是数字或null") from exc


def _canonical_sku_id(value: str) -> str | None:
    text = value.strip().upper()
    if text.isdigit():
        return f"SKU_{int(text):03d}"
    match = re.fullmatch(r"SKU[_-]?(\d+)", text)
    if match:
        return f"SKU_{int(match.group(1)):03d}"
    return text if text.startswith("SKU_") else None


def _normalize_lookup_text(value: str) -> str:
    return "".join(value.split()).casefold()
