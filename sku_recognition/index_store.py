from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog
from .encoder import DinoV2Encoder, model_fingerprint
from .preprocess import PreprocessMode, preprocess_path, preprocess_version


SCHEMA_VERSION = 1


@dataclass
class LoadedIndex:
    directory: Path
    embeddings: np.ndarray
    records: list[dict[str, Any]]
    meta: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_index(index_dir: str | Path) -> LoadedIndex:
    directory = Path(index_dir).expanduser().resolve()
    meta_path = directory / "meta.json"
    records_path = directory / "records.jsonl"
    embeddings_path = directory / "embeddings.npy"
    for path in (meta_path, records_path, embeddings_path):
        if not path.is_file():
            raise FileNotFoundError(f"索引文件不存在: {path}；请先运行 build-index")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        embeddings = np.load(embeddings_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"索引损坏或格式错误: {directory}: {exc}") from exc
    if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
        raise ValueError(f"索引记录数不一致: embeddings={embeddings.shape}, records={len(records)}")
    if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("索引版本不兼容，请重新运行 build-index")
    return LoadedIndex(directory, embeddings.astype(np.float32, copy=False), records, meta)


def build_index(
    catalog: Catalog,
    encoder: DinoV2Encoder,
    index_dir: str | Path,
    preprocess_mode: PreprocessMode = "square-pad",
    batch_size: int = 16,
    incremental: bool = True,
    write_per_sku_features: bool = True,
) -> dict[str, Any]:
    directory = Path(index_dir)
    if not directory.is_absolute():
        directory = catalog.root / directory
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)

    fingerprint = model_fingerprint(encoder.model_source)
    prep_version = preprocess_version(preprocess_mode)
    previous_by_hash: dict[str, np.ndarray] = {}
    reuse_allowed = False
    if incremental:
        try:
            previous = load_index(directory)
            reuse_allowed = (
                previous.meta.get("model_fingerprint") == fingerprint
                and previous.meta.get("preprocess_version") == prep_version
                and previous.embeddings.shape[1] == encoder.dimension
            )
            if reuse_allowed:
                for record, vector in zip(previous.records, previous.embeddings):
                    previous_by_hash.setdefault(record["sha256"], vector)
        except (FileNotFoundError, ValueError, KeyError):
            pass

    discovered: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    for sku, path in catalog.iter_images():
        try:
            digest = sha256_file(path)
        except OSError as exc:
            unreadable.append({"path": str(path), "error": str(exc)})
            continue
        discovered.append(
            {
                "sku_id": sku.sku_id,
                "name": sku.name,
                "path": catalog.relative_display_path(path),
                "absolute_path": str(path),
                "sha256": digest,
            }
        )
    if not discovered:
        raise RuntimeError("没有找到任何参考图。先运行 prepare，并把图片放入 reference_images/SKU_xxx/")

    vectors_by_hash = dict(previous_by_hash)
    pending: dict[str, Path] = {}
    for record in discovered:
        if record["sha256"] not in vectors_by_hash:
            pending.setdefault(record["sha256"], Path(record["absolute_path"]))

    pending_items = sorted(pending.items())
    encoded_count = 0
    for start in range(0, len(pending_items), batch_size):
        items = pending_items[start : start + batch_size]
        arrays: list[np.ndarray] = []
        valid_items: list[tuple[str, Path]] = []
        for digest, path in items:
            try:
                arrays.append(preprocess_path(path, mode=preprocess_mode))
                valid_items.append((digest, path))
            except Exception as exc:
                unreadable.append({"path": str(path), "error": str(exc)})
        if not arrays:
            continue
        batch_vectors = encoder.encode_arrays(arrays, batch_size=batch_size)
        for (digest, _), vector in zip(valid_items, batch_vectors):
            vectors_by_hash[digest] = vector
            encoded_count += 1

    final_records: list[dict[str, Any]] = []
    final_vectors: list[np.ndarray] = []
    for record in discovered:
        vector = vectors_by_hash.get(record["sha256"])
        if vector is None:
            continue
        final_records.append({key: record[key] for key in ("sku_id", "name", "path", "sha256")})
        final_vectors.append(vector)
    if not final_vectors:
        raise RuntimeError("所有参考图均无法读取，索引未生成")

    embeddings = np.stack(final_vectors).astype(np.float32, copy=False)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    sku_ids_indexed = sorted({record["sku_id"] for record in final_records})
    missing_skus = [sku_id for sku_id in catalog.skus if sku_id not in sku_ids_indexed]
    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "catalog": str(catalog.path),
        "catalog_sha256": sha256_file(catalog.path),
        "model_source": encoder.model_source,
        "model_fingerprint": fingerprint,
        "preprocess_mode": preprocess_mode,
        "preprocess_version": prep_version,
        "embedding_dimension": int(embeddings.shape[1]),
        "record_count": len(final_records),
        "sku_count": len(sku_ids_indexed),
    }
    _atomic_save_npy(directory / "embeddings.npy", embeddings)
    _atomic_write_text(
        directory / "records.jsonl",
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in final_records),
    )
    _atomic_write_text(directory / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    if write_per_sku_features:
        rows_by_sku: dict[str, list[int]] = {}
        for row, record in enumerate(final_records):
            rows_by_sku.setdefault(record["sku_id"], []).append(row)
        for sku_id, rows in rows_by_sku.items():
            _atomic_save_npy(catalog.skus[sku_id].feature_file, embeddings[rows])

    return {
        "index_dir": str(directory),
        "reference_records": len(discovered),
        "unique_image_hashes": len({item["sha256"] for item in discovered}),
        "reused_unique_images": len({item["sha256"] for item in discovered} & set(previous_by_hash)),
        "encoded_unique_images": encoded_count,
        "indexed_records": len(final_records),
        "indexed_skus": len(sku_ids_indexed),
        "missing_skus": missing_skus,
        "unreadable_images": unreadable,
        "incremental_cache_compatible": reuse_allowed,
        "device": encoder.device,
        "preprocess_version": prep_version,
    }


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
