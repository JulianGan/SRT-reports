# ArcFace Encoder — 动漫版权分类 Embedding

## 概述

基于 ResNet50 + ArcFace additive angular margin loss 训练的动漫图片 embedding 模型，从 Danbooru2023 数据集（~217K 图片）学习 302 个版权/系列标签的分类。

**训练结果**: epoch 21, best accuracy = 30.24%

## 文件说明

| 文件 | 说明 |
|---|---|
| `encoder.py` | 模型定义 + 推理接口。包含 ArcFace head、ArcFaceModel (ResNet50+BN+Linear) 和 StyleEncoder 推理类 |
| `cli.py` | 命令行工具：编码图片、计算相似度、检索 |
| `__init__.py` | 包初始化，导出 `StyleEncoder` |

## 模型架构

```
ResNet50 backbone (2048-dim)
  → Linear(2048 → 512)
  → BatchNorm1d(512)
  → L2 Normalize
  → ArcFace head (512 → 302 classes, s=15, m=0.2)
```

输出：512 维 L2 归一化 embedding，用余弦相似度比较。

## 使用示例

```python
from artstyle_encoder import StyleEncoder

encoder = StyleEncoder()

# 编码单张图片
emb = encoder.encode("image.webp")  # np.ndarray (512,)

# 计算两张图的风格相似度
sim = encoder.similarity("a.webp", "b.webp")  # float

# 在 gallery 中检索
results = encoder.search("query.webp", ["img1.jpg", "img2.jpg"], top_k=10)
```

## 命令行

```bash
# 编码
python cli.py encode image.webp

# 相似度
python cli.py sim a.webp b.webp

# 批量检索
python cli.py search query.webp --gallery gallery_folder/ --top-k 10
```

## ArcFace 原理

ArcFace (Additive Angular Margin) 在特征和权重归一化后的余弦空间中添加角度 margin `m`:

```
cos(θ + m) 代替 cos(θ)
```

这会迫使同类图片在超球面上更紧密地聚集，增强类别区分度。

训练超参数：`s=15.0`, `m=0.2`

## 局限性

- 训练目标是**版权标签分类**（如 pokemon、touhou），不是艺术家风格
- Embedding 空间被压缩：随机图片间余弦平均 ~0.49
- 同版权图片高度聚集 → 适合版权过滤，不适合风格检索
- Hourly eval: cpr=6/10 (Stage A epoch 5 checkpoint)

## 依赖

- PyTorch >= 1.12
- torchvision
- numpy, Pillow
