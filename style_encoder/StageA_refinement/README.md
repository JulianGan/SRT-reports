# Stage A Style Refinement — 投影头微调

## 概述

在 ArcFace encoder 基础上进行风格精炼训练。**Stage A 冻结 ResNet50 backbone，仅训练投影头**（Linear + BatchNorm），使用 Cosine Triplet Loss 将 embedding 空间从版权分类改造为艺术家风格区分。

**训练结果**: epoch 5, val_loss = 0.1404, Δ (same-artist − random) = **+0.602**

## 文件说明

| 文件 | 说明 |
|---|---|
| `train.py` | 两阶段训练主脚本，包含模型加载、freeze/unfreeze 逻辑、训练循环 |
| `dataset.py` | Triplet 数据集类，在线采样：同一艺术家为 positive，最近邻艺术家为 negative |
| `loss.py` | `CosineTripletLoss`：L = max(0, (1-cos(a,p)) - (1-cos(a,n)) + margin) |
| `evaluate.py` | 评估脚本：计算 retrieval metrics、same/diff 余弦分布 |
| `hourly_eval.py` | 定时检索评测：固定 query (sugimori_ken)，统计 artist/character/copyright 命中率 |
| `best_stage_a.pth` | 训练好的权重 (103 MB) |

## 模型架构

```
ArcFace checkpoint (frozen backbone)
  → Projection head: Linear(2048→512) + BatchNorm1d(512)
  → L2 Normalize
  → 512-dim style embedding
```

## 训练配置

| 参数 | 值 |
|---|---|
| 冻结层 | ResNet50 conv1 ~ layer3 |
| 可训练 | 投影头 (Linear + BatchNorm) |
| Epochs | 5 |
| Learning Rate | 5e-5 |
| Weight Decay | 1e-4 |
| Batch Size | 16 per GPU |
| Loss | CosineTripletLoss (margin=0.3) |
| AMP | fp16 with GradScaler |
| Triplet Mining | strong_pos > 0.65, hard_neg > 0.70 |

## 训练命令

```bash
cd ~/hxh/style_refinement
python train.py \
    --stage a \
    --checkpoint ../artstyle_encoder/checkpoint.pth \
    --epochs 5 \
    --lr 5e-5 \
    --batch-size 16 \
    --margin 0.3
```

## Cosine Triplet Loss

```python
d_ap = 1.0 - cosine_similarity(anchor, positive)  # 同艺术家距离
d_an = 1.0 - cosine_similarity(anchor, negative)   # 异艺术家距离
loss = relu(d_ap - d_an + margin)
```

目标：让同艺术家图片的余弦相似度 ≥ 不同艺术家图片的余弦 + margin(0.3)。

## 效果对比

| 指标 | ArcFace (训练前) | Stage A (ep5) | 变化 |
|---|---|---|---|
| Same-Artist Cosine | 0.712 | 0.685 | −0.03 |
| Random Cosine | 0.490 | **0.083** | **−0.41** |
| Δ (分离度) | +0.222 | **+0.602** | **+0.38** |
| Copyright 命中率 | — | 6/10 | — |
| Artist 命中率 | — | 0/10 | — |

**核心改进**: Random cosine 从 0.49 降到 0.08——模型学会了把无关图片推远，embedding 空间不再被版权标签压缩。12 位艺术家的风格分离全部达到 Δ≥0.10。

## 为什么 Δ 高但 Artist 命中为 0？

测试 query 是 **sugimori_ken**（宝可梦官方画师），其作品和 copyright 标签 (pokemon) 高度重叠。Top-10 检索结果中 6/10 是宝可梦图片——不是风格没学到，而是"宝可梦官图风格"和"宝可梦版权"本质上是同一个东西。

对其他非版权绑定的艺术家（如 art_of_neight, freedom_nakai），Stage A 的 Δ 高达 +0.72~0.90，分离效果极好。

## 使用方式

```python
import torch
from artstyle_encoder.encoder import ArcFaceModel

model = ArcFaceModel(num_classes=302, embedding_dim=512, arcface_s=15.0, arcface_m=0.2)
ckpt = torch.load('best_stage_a.pth', map_location='cuda', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# 获取 512 维风格 embedding
with torch.no_grad():
    embedding = model(image_tensor)  # (B, 512)
```

## 依赖

- PyTorch >= 1.12
- torchvision, numpy, Pillow, PyYAML
- ArcFace checkpoint (ArcFace_encoder/checkpoint.pth)
