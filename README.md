# WA2 商超 SKU 识别

基于 DINOv2 参考图检索的 107 类商品识别模块，支持：

- 单商品图片查询，输出 Top-K SKU 与商品信息；
- 整张货架图多商品检测和中文标注；
- 输入商品名称，只定位该 SKU 的全部实例；
- SAM3、OpenCV、手工 ROI 等候选框模式；
- 验证集评估、拒识阈值标定和参考图库增量更新。

仓库包含代码、107 个 SKU 配置和对应独立参考图。模型权重、运行缓存、生成索引和测试输出不在仓库中。

## 目录

```text
sku_recognition/        核心 Python 代码
reference_images/       SKU_001～SKU_107 独立参考图
sku_catalog.yaml        SKU 编号、名称和参考图目录
shelf_layout.yaml       货架槽位模板
stations.yaml           机器人定点模板
scripts/                可选依赖安装脚本
tests/                  单元测试和少量测试图片
docs/                   完整使用和团队集成文档
run_sku.sh              统一命令入口
```

## 1. 准备 Python 环境

推荐 Python 3.10～3.12，并使用已有 CUDA 版 PyTorch 环境：

```bash
python3 -m pip install -r requirements-dinov2.txt
```

启动脚本按以下顺序选择解释器：

1. 环境变量 `SKU_PYTHON`；
2. 已安装的 Isaac Sim `/data/isaac/isaacsim/python.sh`；
3. 系统 `python3`。

例如：

```bash
export SKU_PYTHON="$HOME/miniconda3/envs/sku/bin/python"
```

项目默认离线加载模型。若首次需要联网下载，可给具体命令添加 `--allow-download`，并执行 `export SKU_OFFLINE=0`。

## 2. 准备 DINOv2 权重

本项目使用 `facebook/dinov2-with-registers-base`。权重不应提交到 Git。

任选一种方式：

```bash
export DINOV2_MODEL_PATH=/absolute/path/to/dinov2-with-registers-base
```

或放到：

```text
models/dinov2/config.json
models/dinov2/model.safetensors
```

代码也会自动查找 Hugging Face 默认缓存中的已有快照。

## 3. 检查数据并构建索引

```bash
./run_sku.sh doctor
./run_sku.sh audit
./run_sku.sh build-index --device cuda
```

`dinov2_index/` 是本机生成物，克隆后必须至少构建一次。以后向某个 `reference_images/SKU_XXX/` 增加照片后，再运行同一条 `build-index` 命令即可增量更新，不需要重新训练 DINOv2。

## 4. 常用命令

Linux 路径使用 `/`，不要写 Windows 反斜杠 `\`。

单商品查询：

```bash
./run_sku.sh query \
  --image tests/tests/NFCjuzhi.jpg \
  --top-k 5 \
  --output result.json
```

整图检测（不使用 SAM3，启动快）：

```bash
mkdir -p outputs
./run_sku.sh detect \
  --image tests/tests/shelf.jpg \
  --output outputs/shelf_detected.jpg \
  --proposal-mode contours \
  --device cuda
```

整图检测（SAM3 候选框，通常效果更好但首次加载较慢）：

```bash
./run_sku.sh detect \
  --image tests/tests/shelf.jpg \
  --output outputs/shelf_detected.jpg \
  --proposal-mode sam3 \
  --sam3-model "$SAM3_MODEL_PATH" \
  --device cuda
```

按商品名称定位：

```bash
./run_sku.sh locate \
  --image tests/tests/shelf.jpg \
  --product-name "商品名称" \
  --output outputs/target.jpg \
  --proposal-mode sam3 \
  --device cuda
```

查看所有参数：

```bash
./run_sku.sh --help
./run_sku.sh detect --help
```

## 5. 可选：配置 SAM3

SAM3 只负责从整图生成商品实例候选框，DINOv2 再将每个框精确匹配到 107 个 SKU。没有 SAM3 时仍可使用 `contours`、`opencv` 或 `manual` 模式。

设置本地 SAM3 权重：

```bash
export SAM3_MODEL_PATH=/absolute/path/to/sam3
```

SAM3 使用 Transformers 5.13.1，而 DINOv2 主环境使用 Transformers 4.x。先安装公共依赖，再把新版 Transformers 隔离到 `vendor/`：

```bash
python3 -m pip install -r requirements-sam3.txt
./scripts/setup_sam3_vendor.sh
```

如果某些运行依赖位于额外目录，可用冒号分隔：

```bash
export SKU_EXTRA_PYTHONPATH=/path/to/dependency_bundle:/another/path
```

如果 SAM3 需要另一个 Python 解释器：

```bash
export SAM3_PYTHON=/path/to/python
```

注意：当前运行时检查仍要求项目 `vendor/transformers_5_13_1` 完整；这是为了避免主环境的 Transformers 版本冲突。

## 6. 参考图维护

每个 SKU 的照片只放入对应目录，例如：

```text
reference_images/SKU_057/front.jpg
reference_images/SKU_057/left.jpg
reference_images/SKU_057/right.jpg
```

建议每个 SKU 至少 6 张：正面、左右角度、不同距离、轻微遮挡和现场光照。图片中尽量只保留单个商品主体；同一图片不要复制到多个 SKU。修改后执行：

```bash
./run_sku.sh audit
./run_sku.sh build-index --device cuda
```

## 7. 机器人项目集成

本仓库是独立算法模块，不是完整 ROS 包。团队的 `cv_source` 工程可将它放到 `src/` 下，再由 ROS 节点调用 CLI 或直接导入 `sku_recognition`。部署前应固定相机、输入分辨率、候选框模式、置信度阈值和 GPU 环境；详见 [docs/团队集成说明.md](docs/团队集成说明.md)。

## 8. 测试

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

更详细的参数、数据采集和检测说明见 `docs/`。
