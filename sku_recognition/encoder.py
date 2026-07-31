from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np




def _local_model_candidates() -> list[Path]:
    project_root = Path(__file__).resolve().parents[1]
    hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    snapshot_root = hf_home / "hub" / "models--facebook--dinov2-with-registers-base" / "snapshots"
    candidates = [project_root / "models" / "dinov2"]
    if snapshot_root.is_dir():
        candidates.extend(
            sorted(
                (item for item in snapshot_root.iterdir() if item.is_dir()),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        )
    return candidates

class DependencyError(RuntimeError):
    pass


def discover_model(model: str | Path | None = None) -> str:
    if model:
        expanded = Path(str(model)).expanduser()
        return str(expanded.resolve()) if expanded.exists() else str(model)
    from_env = os.environ.get("DINOV2_MODEL_PATH")
    if from_env:
        return discover_model(from_env)
    for candidate in _local_model_candidates():
        has_weights = any(candidate.glob("*.safetensors")) or any(candidate.glob("pytorch_model*.bin"))
        if (candidate / "config.json").is_file() and has_weights:
            return str(candidate)
    raise FileNotFoundError(
        "未找到DINOv2模型。请设置 DINOV2_MODEL_PATH，或将模型放入 <项目>/models/dinov2；也会自动检查Hugging Face本地缓存。"
    )


def model_fingerprint(model: str | Path) -> str:
    path = Path(str(model)).expanduser()
    digest = hashlib.sha256()
    if not path.is_dir():
        digest.update(str(model).encode("utf-8"))
        return f"model-id:{digest.hexdigest()}"
    files = [path / "config.json"] + sorted(path.glob("*.safetensors")) + sorted(path.glob("pytorch_model*.bin"))
    files = [item for item in files if item.is_file()]
    if not files:
        raise FileNotFoundError(f"模型目录没有config或权重文件: {path}")
    for item in files:
        digest.update(item.name.encode("utf-8"))
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
    return f"sha256:{digest.hexdigest()}"


class DinoV2Encoder:
    def __init__(
        self,
        model: str | Path | None = None,
        device: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise DependencyError(
                "缺少DINOv2运行依赖。请先执行: python3 -m pip install -r requirements-dinov2.txt"
            ) from exc

        self.torch = torch
        self.model_source = discover_model(model)
        self.device = self._resolve_device(device)
        try:
            self.model = AutoModel.from_pretrained(
                self.model_source,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise RuntimeError(f"无法加载DINOv2模型 {self.model_source}: {exc}") from exc
        self.model.eval().to(self.device)
        self.dimension = int(self.model.config.hidden_size)

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if self.torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not self.torch.cuda.is_available():
            raise RuntimeError("指定了CUDA，但当前PyTorch检测不到可用GPU；请改用 --device cpu")
        if device not in {"cpu", "mps"} and not device.startswith("cuda"):
            raise ValueError("device 必须是 auto、cpu、mps 或 cuda[:编号]")
        return device

    def encode_arrays(self, arrays: Sequence[np.ndarray], batch_size: int = 16) -> np.ndarray:
        if not arrays:
            return np.empty((0, self.dimension), dtype=np.float32)
        if batch_size < 1:
            raise ValueError("batch_size 必须大于0")
        outputs: list[np.ndarray] = []
        for start in range(0, len(arrays), batch_size):
            batch = np.stack(arrays[start : start + batch_size], axis=0)
            pixel_values = self.torch.from_numpy(batch).to(self.device)
            with self.torch.inference_mode():
                result = self.model(pixel_values=pixel_values, interpolate_pos_encoding=True)
                features = getattr(result, "pooler_output", None)
                if features is None:
                    features = result.last_hidden_state[:, 0, :]
                features = self.torch.nn.functional.normalize(features.float(), p=2, dim=1)
            outputs.append(features.cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)
