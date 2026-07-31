# Third-Party Notices

本仓库自身代码和数据的授权方式应由项目负责人发布前确定。本文件只说明外部组件，不能替代各上游项目的许可证文本。

## Python 依赖

运行时使用的主要第三方项目包括 PyTorch、TorchVision、Transformers、Hugging Face Hub、DINOv2、NumPy、Pillow、PyYAML、OpenCV、Safetensors、HTTPX 和 Typer。它们通过用户环境或 `vendor/` 本地目录安装，仓库不分发这些项目的完整源码或二进制包。

发布或部署前，请根据实际安装版本查看并遵守各项目随包提供的 `LICENSE`/metadata。依赖名称与版本范围见：

- `requirements-dinov2.txt`
- `requirements-sam3.txt`
- `scripts/setup_sam3_vendor.sh`

## 模型权重

DINOv2 与 SAM3 模型权重不包含在本仓库中，也不应直接提交到 GitHub。使用者须从有权使用的来源自行取得，并遵守对应模型许可证和使用条款。

## 商品图片和配置

`reference_images/`、`sku_catalog.yaml`、`shelf_layout.yaml` 和 `stations.yaml` 可能包含业务数据。将仓库设为公开前，项目负责人应确认商品图片、品牌素材、货架布局和机器人定点信息允许对外披露。
