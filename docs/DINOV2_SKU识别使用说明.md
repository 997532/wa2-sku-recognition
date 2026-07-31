# DINOv2 商品 SKU 识别：代码与操作说明

整图多商品检测已经实现，推荐直接看 [整图多商品精确SKU检测使用说明.md](整图多商品精确SKU检测使用说明.md)。本文件保留单商品建库、查询、补图和阈值标定的完整说明。

## 1. 这套代码解决什么问题

输入一张只包含一个主要商品的照片，程序会用本地 DINOv2 模型与参考图库做余弦相似度检索，输出：

- SKU 编号、商品名称、别名、品牌、规格/口味、包装类型；
- 标准货位 `default_slots`；
- Top-k 候选、相似度、命中的参考图；
- `MATCH`、`AMBIGUOUS`、`UNKNOWN` 或 `UNCALIBRATED` 状态。

这不是重新训练一个 107 类分类器，而是“冻结 DINOv2 + 参考图库检索”。目前每类照片很少，这种方式便于补一批照片后立即增量更新，也能明确拒绝未知或难以区分的商品。

对于一张图包含多个商品的场景，`detect` 命令先用本机已有 SAM3 生成全部商品实例框，再逐框检索到具体 SKU；也支持 OpenCV 快速模式、混合模式和固定 ROI。

PDF 中的完整任务还包括实体外卖清单识别、货架缺货判断、抓取与放置。本目录中的代码完成“单商品图片 → SKU 信息”和“整图 → 多个具体 SKU 框与数量”视觉子模块；仍不要把它当成整套机器人比赛程序。

## 2. 已整理的数据

- `sku_catalog.yaml`：107 个唯一 SKU。
- `shelf_layout.yaml`：122 个货位；同一 SKU 可以出现在多个货位。
- `reference_images/SKU_xxx/`：每个目录保存该 SKU 的独立商品照片。

仓库不包含 Word/PDF 原始资料、自动裁剪脚本或旧的绝对路径映射文件。当前参考图适合冷启动；正式部署仍建议每类补充多角度现场照片。

## 3. 文件结构

```text
wa2_sku_recognition/
├── sku_catalog.yaml
├── shelf_layout.yaml
├── stations.yaml
├── reference_images/             # 建库图，按SKU分目录
├── validation_images/            # 本机独立验证图，不提交
├── dinov2_index/                 # 本机生成的全局向量索引
├── sku_recognition/              # 识别代码
├── requirements-dinov2.txt
└── docs/
```

## 4. 使用已有 Python 环境

进入克隆后的项目目录，优先复用已经装有 CUDA 版 PyTorch 的 Python：

```bash
cd /path/to/wa2_sku_recognition
export SKU_PYTHON=/path/to/python
export DINOV2_MODEL_PATH=/path/to/dinov2-with-registers-base
./run_sku.sh doctor
```

若未设置 `SKU_PYTHON`，启动脚本会依次尝试已有 Isaac Sim Python 和系统 `python3`。DINOv2 权重也可放到项目的 `models/dinov2/`，或保存在 Hugging Face 默认本地缓存。

## 5. 建立索引

先看图库完整度：

```bash
./run_sku.sh audit
```

CPU 建索引：

```bash
./run_sku.sh build-index --device cpu --batch-size 4
```

CUDA 可用时：

```bash
./run_sku.sh build-index --device cuda --batch-size 16
```

输出包括 `dinov2_index/embeddings.npy`、`records.jsonl`、`meta.json`，以及目录中原先约定的 `dinov2_features/SKU_xxx.npy`。后续增删参考图后执行同一条命令即可；未变化图片按 SHA-256 复用旧向量，删除的图片也会从新索引移除。模型或预处理改变时会自动全量重建。也可以显式加 `--full` 强制全量重建。

## 6. 查询一张商品照片

```bash
./run_sku.sh query \
  --image "/绝对路径/待识别商品.jpg" \
  --top-k 5 \
  --output result.json
```

照片要求：

- 一张图只放一个主要商品；商品尽量占画面 60%–90%；
- 尽量包含包装正面和口味文字，避免严重反光、遮挡和运动模糊；
- 如果原图背景很大，可给出像素裁剪框：

```bash
./run_sku.sh query \
  --image query.jpg \
  --crop 120,80,820,1050 \
  --top-k 5
```

如果任务清单已经限定允许出现的商品，可设置候选范围：

```bash
./run_sku.sh query \
  --image query.jpg \
  --candidate-skus SKU_001,SKU_002,SKU_006
```

不要把当前货位直接当成商品身份，因为“巡查归位”任务本身就会出现错放商品。

为避免制造虚假的高置信度，程序仍会用全 107 个 SKU 计算 Top1/Top2；`--candidate-skus` 只是最终允许范围，不会把范围外的相似包装从 margin 计算中删除。

状态含义：

- `MATCH`：通过已标定的相似度和 Top1/Top2 差值阈值；
- `UNKNOWN`：最高相似度仍太低，可能不是图库商品或照片质量差；
- `AMBIGUOUS`：前两名太接近，需人工检查或补图；
- `UNCALIBRATED`：仍返回最可能的 SKU 和 Top-k，但阈值尚未用独立照片标定，不能当成可靠自动判定。

## 7. 补拍照片与标定阈值

每个 SKU 建议补拍 6–12 张建库图：正面、左右约 20°–30°、轻微俯仰、不同距离和现场光照。例如：

```text
reference_images/SKU_001/front_01.jpg
reference_images/SKU_001/left_01.jpg
reference_images/SKU_001/right_01.jpg
```

另外保留每类 3–5 张独立验证图：

```text
validation_images/SKU_001/test_01.jpg
```

验证图不能从建库图复制，也不要把同一段连拍拆到两边。最好再准备一些不属于这 107 个 SKU 的商品图放到 `unknown_images/`。

补图并重新建索引后运行：

```bash
./run_sku.sh evaluate \
  --validation-dir validation_images \
  --unknown-dir unknown_images \
  --target-precision 0.98 \
  --output calibration.json
```

程序会给出 Top-1/Top-5 准确率，并根据验证样本推荐全局相似度阈值和差值阈值。正式查询时加载：

```bash
./run_sku.sh query \
  --image query.jpg \
  --calibration calibration.json
```

如果没有未知商品验证图，报告会明确警告：该阈值尚未充分验证 `UNKNOWN` 拒识能力。

## 8. 原始文档图片说明

本发布仓库只保留已经确认并手工裁剪过的独立参考图，不包含从 Word 自动提取或裁剪图片的代码。不要使用旧映射文件覆盖 `reference_images/`。

## 9. 下一阶段建议

当前代码已经把整图中的商品定位、逐框 SKU 检索、未知拒识和中文标注串起来。现场验证后，若同品牌不同口味仍大量混淆，最有效的升级是补充每个 SKU 的多角度现场参考图，并考虑包装文字 OCR 二次重排，而不是立即微调 DINOv2。

如果将来 Isaac Sim 环境被删除，再考虑按 `requirements-dinov2.txt` 建独立环境；当前没有这个必要。
