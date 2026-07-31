# 整图多商品精确 SKU 检测使用说明

## 1. 最终输出是什么

这套代码不是只识别“饮料、零食、日用品”等大类。每个通过校验的框都会输出目录中的具体 SKU，例如：

```text
SKU_001  NFC桔汁
SKU_036  乐事原味薯片
```

处理链路如下：

```text
整张商品图
  → SAM3 找出每件商品的实例框
  → SAM3 子进程退出并释放显存
  → DINOv2 将每个框与 107 个 SKU 参考图库逐一比较
  → 对前两名接近的框，用 SIFT 包装纹理 + RANSAC 几何关系做保守复核
  → 相似度阈值 + Top1/Top2 差值阈值拒绝未知或歧义商品
  → 输出中文标注图和 JSON
```

SAM3 只负责“商品在哪里”，不会决定 SKU 名称。最终 SKU 从 107 个参考 SKU 中检索；DINOv2 前两名接近时，只有包装局部特征形成足够强且唯一的几何对应才允许消除歧义，否则程序不会硬猜。

## 2. 运行资源

仓库不包含 Python 环境和模型权重。使用者应准备已有 CUDA 版 PyTorch 环境，并设置：

```bash
export SKU_PYTHON=/path/to/python
export DINOV2_MODEL_PATH=/path/to/dinov2-with-registers-base
export SAM3_MODEL_PATH=/path/to/sam3
```

SAM3 与 DINOv2 使用不同版本的 Transformers。项目通过独立子进程和 `vendor/transformers_5_13_1/` 隔离 SAM3 版本，避免两个模型互相污染。

## 3. 第一次运行

进入克隆后的项目目录：

```bash
cd /path/to/wa2_sku_recognition
```

按根目录 `README.md` 配置环境和模型，然后检查环境、DINOv2、SAM3 和 GPU：

```bash
./run_sku.sh doctor
```

重点确认：

```text
ready_for_inference: True
sam3: ... "ready": true ...
ready_for_scene_detection: True
```

如果 `dinov2_index/` 已存在，不需要重复建索引。只有参考图发生增删时才重新执行：

```bash
./run_sku.sh build-index --device cuda --batch-size 16
```

## 4. 推荐命令：速度与效果平衡

```bash
mkdir -p outputs

./run_sku.sh detect \
  --image "/绝对路径/多商品照片.jpg" \
  --output "outputs/多商品照片_annotated.jpg" \
  --json-output "outputs/多商品照片_detections.json"
```

默认 `--proposal-mode auto`：

1. 优先以 `product` 文本提示运行一次 SAM3；
2. SAM3 子进程退出后，DINOv2 批量识别所有框；
3. 如果 SAM3 运行组件异常或没有有效框，自动回退到 OpenCV；
4. 是否回退、使用的模型、提示词和阈值都会记录在 JSON 的 `proposal_backend` 中。

全物体 `detect` 默认执行严格互斥筛选：候选框按综合置信度排序，只保留与已选框完全不相交的框。被删除的重叠框数量记录在 JSON 的 `overlap_suppressed_count`，策略记录为 `overlap_policy: strict_no_intersection`。标注图使用紧凑的“SKU编号 + 商品名”，完整分数和待复核状态仍在 JSON 中。

若确实需要查看遮挡或嵌套候选，可显式恢复旧行为：

```bash
./run_sku.sh detect \
  --image "/绝对路径/货架照片.jpg" \
  --output "outputs/允许重叠.jpg" \
  --allow-overlapping-boxes
```

Linux 路径请使用 `/`，路径中有中文或空格时加双引号。不要写成 Windows 的 `tests\tests\xxx.jpg`，反斜杠会被 Bash 当成转义字符。

## 5. 按商品名称只定位指定 SKU

如果已经知道要找的商品名称，只希望在图片中框出这个商品，使用 `locate`：

```bash
./run_sku.sh locate \
  --image "/绝对路径/货架照片.jpg" \
  --product-name "三色藜麦" \
  --output "outputs/三色藜麦_标注.jpg" \
  --json-output "outputs/三色藜麦_定位.json"
```

`--product-name` 也可以简写为 `--name`，并支持 SKU 编号，例如：

```bash
./run_sku.sh locate \
  --image "tests/货架照片.jpg" \
  --name "SKU_057" \
  --output "outputs/SKU_057.jpg"
```

程序会标出图中通过校验的全部目标实例；没有找到时仍会生成未加框的输出图和 JSON。虽然只输出指定商品，但全部 SKU 仍参与相似度和 Top1/Top2 差值比较，因此不会把图片中的任意包装强制标成用户输入的商品。`locate` 支持与 `detect` 相同的 `--proposal-mode`、SAM3、手工 ROI、阈值和速度参数。

## 6. 三种运行档位

| 目标 | 参数 | 特点 |
|---|---|---|
| 平衡，推荐 | `--proposal-mode sam3` 或默认 `auto` | 一次 SAM3 + DINOv2 批量识别 |
| 最快 | `--proposal-mode contours` | 不加载 SAM3；纯色背景较稳，复杂货架可能漏检 |
| 更高召回 | `--proposal-mode hybrid` | 合并 SAM3、OpenCV 候选，DINOv2 计算量更大 |

强制使用 SAM3、且不允许静默回退：

```bash
./run_sku.sh detect \
  --image "/绝对路径/多商品照片.jpg" \
  --output "outputs/result_annotated.jpg" \
  --proposal-mode sam3
```

复杂货架可以在同一次 SAM3 会话中增加提示词。视觉特征只计算一次，但提示词越多，后续候选框和 DINOv2 计算量也会增加：

```bash
./run_sku.sh detect \
  --image "/绝对路径/货架照片.jpg" \
  --output "outputs/shelf_annotated.jpg" \
  --proposal-mode hybrid \
  --sam3-prompt product \
  --sam3-prompt bottle \
  --sam3-prompt box \
  --sam3-prompt bag \
  --sam3-prompt can
```

固定相机和固定货位时，手工 ROI 通常最快、最稳。准备 `boxes.json`：

```json
{
  "boxes": [
    [20, 30, 220, 420],
    [240, 30, 450, 420]
  ]
}
```

然后运行：

```bash
./run_sku.sh detect \
  --image "/绝对路径/固定机位.jpg" \
  --output "outputs/fixed_annotated.jpg" \
  --proposal-mode manual \
  --boxes-json boxes.json
```

## 7. 输出怎么看

输出图片中：

- 已经过正式阈值标定的 `MATCH` 使用按 SKU 分配的颜色；
- 冷启动阈值结果使用橙色，并显示“待复核”；
- 未通过相似度阈值的框会被拒识；Top1/Top2 差值不足时，只有强且唯一的包装几何证据才会进入“待复核”，否则同样拒识。

顶层状态：

- `OK`：检测结果已使用正式阈值；
- `PROVISIONAL_RESULTS`：找到了具体 SKU，但当前阈值仍是冷启动值，需要复核；
- `NO_CONFIDENT_DETECTION`：有商品候选框，但没有任何框通过 SKU 校验；
- `NO_PROPOSALS`：没有找到商品实例框，仍会正常输出原图和 JSON。

每个 `detections` 项包含：

- `sku_id`、`name`、品牌、规格、口味、默认货位等目录信息；
- `bbox`：原图中的定位框 `[x1,y1,x2,y2]`，`x2/y2` 为不包含边界；
- `crop_bbox`：送入 DINOv2 的轻微外扩裁剪框；标注与 NMS 仍使用原始定位框；
- `score`：DINOv2 对具体 SKU 的相似度；
- `top2_sku_id`、`top2_score`、`top1_top2_margin`；
- `proposal_source`、`proposal_objectness`、`proposal_prompt`；
- `classification_method`：`dinov2` 或 `dinov2+sift`，以及几何内点证据；
- `status`、`needs_human_review` 和阈值来源。

如果使用 `--candidate-skus`，全 107 个 SKU 仍参与 Top1/Top2 比较；该参数只是业务允许列表，不能通过隐藏相似 SKU 人为抬高置信度。

## 8. 当前准确率边界

现在 107 个 SKU 基本都只有一张按 Word 中现成单品显示区域恢复的冷启动参考图。代码输出的是具体 SKU，但“一类一图”还不足以保证真实货架上的生产级准确率，尤其是同品牌、不同口味或不同规格但包装很像的商品。

正式使用前，每个 SKU 建议补：

- 6–12 张建库图：正面、左右角度、轻微俯仰、不同距离和现场光照；
- 3–5 张独立验证图：不能与建库图重复；
- 一批不属于 107 个 SKU 的未知商品图，用于验证拒识。

`SKU_058 慢碳十色糙米` 与 `SKU_059 高纤七色糙米` 在 Word 中引用同一张原始合照，但各自带有不同的 Word 显示裁剪框；当前图库已按这两个现成裁剪框生成独立参考图。后续仍建议补充机器人现场拍摄的独立照片。

## 9. 正式阈值标定

冷启动默认值是：

```text
DINOv2 similarity >= 0.50
Top1 - Top2 margin >= 0.02
```

这些值只用于把流程跑通，因此结果会标为 `PROVISIONAL_RESULTS`。准备好独立验证图后：

```bash
./run_sku.sh evaluate \
  --validation-dir validation_images \
  --unknown-dir unknown_images \
  --target-precision 0.98 \
  --output calibration.json
```

整图检测时加载标定结果：

```bash
./run_sku.sh detect \
  --image "/绝对路径/多商品照片.jpg" \
  --output "outputs/calibrated_annotated.jpg" \
  --calibration calibration.json
```

验证图最好来自真实整图经人工框选后的商品裁剪，这样阈值更接近 SAM3 实际裁剪分布。商品实例的漏检率还需要另外用带真值框的整图评估。

## 10. 常见问题

### SAM3 太慢

先确认用户终端中的 `doctor` 能看到 RTX 4080。默认 `--sam3-device auto` 会自动使用 CUDA。需要快速预览时：

```bash
--proposal-mode contours
```

不要为了加速随意降低 DINOv2 的 SKU 阈值；那会增加错认，而不是只影响速度。

SIFT 只在 DINOv2 前两名差距不足时检查前 5 个 SKU，因此默认开销较小。极端追求速度时可加 `--no-geometric-verification`，但相似包装的拒识率会升高。

### 框到了商品但没有名称

查看 JSON 的 `rejection_counts`：

- `below_similarity_threshold`：最高 SKU 相似度不够；
- `ambiguous_top1_top2`：前两个具体 SKU 太接近；
- `indistinguishable_reference_data`：两个 SKU 的参考图完全相同。

优先补拍对应 SKU 的参考图，不建议直接把阈值降得很低。

### SAM3 没有找到某种包装

可尝试 `hybrid`，并增加英文提示词 `bottle`、`box`、`bag`、`can` 或 `cup`。提示词只是定位用途，不会把最终结果粗略输出成 bottle/box；最终标签仍然必须是目录中的具体 SKU。

## 11. 相关代码

- `sku_recognition/sam3_worker.py`：隔离加载本地 SAM3 Video 权重，返回全部实例；
- `sku_recognition/sam3_bridge.py`：启动子进程、校验和去重候选框；
- `sku_recognition/proposals.py`：OpenCV 与手工 ROI 候选；
- `sku_recognition/scene_recognizer.py`：DINOv2 批量检索、阈值拒识和 NMS；
- `sku_recognition/geometric_verifier.py`：歧义候选的包装纹理与 RANSAC 几何校验；
- `sku_recognition/annotate.py`：中文 SKU 名称与置信度标注；
- `sku_recognition/cli.py`：`detect` 命令入口。
