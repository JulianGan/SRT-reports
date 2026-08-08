# CLIP / ArcFace / Stage A — 动漫风格 Embedding 对比报告
# 这个项目的目的是对图片进行encode，从而达到相同画风夹角更小，不同画风夹角更大的目的。

**日期**: 2026-08-09
**数据**: Danbooru 228,553 images, 9,729 artists, 302 copyright classes
**对比模型**: CLIP ViT-B/32 | ArcFace (ResNet50 + ArcFace) | Stage A (ArcFace + Triplet 微调)

---

## 一、模型简介

| 模型 | 架构 | 训练目标 | Embedding 维度 |
|---|---|---|---|
| **CLIP ViT-B/32** | ViT-B/32 + Text Encoder | 图文对比学习 (LAION-2B) | 512 |
| **ArcFace (ep21)** | ResNet50 + ArcFace(s=15,m=0.2) | 302 版权标签分类 (Danbooru) | 512 |
| **Stage A (ep5)** | ArcFace 基础上冻结 backbone，仅训练投影头 | CosineTriplet Loss，艺术家风格区分 | 512 |

---

## 二、核心指标：同艺术家 vs 随机图片余弦相似度

**方法**: 对 12 位艺术家的 val 图像，分别计算 query 与同艺术家图片、与 10 张随机图片的平均余弦相似度。Δ = Same − Random，越大表示风格分离越强。

```
Model              Same-Artist    Random       Δ        Δ≥0.10
──────────────────────────────────────────────────────────────
CLIP ViT-B/32        0.701        0.572      +0.129      7/12
ArcFace (ep21)       0.712        0.490      +0.222      8/12
Stage A (ep5)        0.685        0.083      +0.602     12/12
```

```
         Same-Artist         Random              Δ
         ←越高越好→         ←越低越好→         ←越大越好→
         
CLIP     ██████████████      ███████████        +0.13
ArcFace  ██████████████      ██████████         +0.22
Stage A  ██████████████      ██                 +0.60  ★
```

### 逐艺术家详情

```
Artist                     CLIP Δ     ArcFace Δ    Stage A Δ    最佳
─────────────────────────────────────────────────────────────────────
wakatsuki_misato            -0.04       +0.07        +0.35      Stage A
yumu_(8181018)              +0.21       +0.34        +0.48      Stage A
freedom_nakai               +0.26       +0.29        +0.90      Stage A ★
art_of_neight               +0.11       +0.09        +0.72      Stage A ★
kazuma_(theworld000021)     +0.08       +0.26        +0.52      Stage A
yuni_0205                   +0.20       +0.11        +0.55      Stage A
hazuki_haru                 +0.01       +0.37        +0.66      Stage A
nephlite                    +0.14       +0.02        +0.57      Stage A
watarai_keiji               +0.15       +0.67        +0.41      ArcFace
ayumi_(830890)              +0.20       +0.01        +0.84      Stage A ★
ameno_(a_meno0)             +0.12       +0.21        +0.52      Stage A
chatsune_(white_lolita)     +0.11       +0.24        +0.68      Stage A
─────────────────────────────────────────────────────────────────────
AVERAGE                     +0.13       +0.22        +0.60      Stage A
```

---

## 三、检索示例对比

Query: **sugimori_ken**（宝可梦官方画师）画 sabrina_(pokemon)

```
CLIP       QUERY   0.78 DIFF   0.76 DIFF   0.75 DIFF   0.75 CPR    0.75 DIFF
                    justeeeeth  sarcophage  hyou        habatakuhi  king_of_u.

ArcFace    QUERY   0.96 CPR    0.95 DIFF   0.95 DIFF   0.94 CPR    0.94 CPR
                    yukifuri    norasuko    akiosketch  kotone1115  tirarizun

Stage A    QUERY   0.87 DIFF   0.84 CPR    0.84 CPR    0.83 CPR    0.83 CPR
                    cremanata   nanaki      nullma      kousuke091  tirarizun
```

### 观察

| 维度 | CLIP | ArcFace | Stage A |
|---|---|---|---|
| TOP-1 余弦 | 0.78 (最低) | 0.96 (极高) | 0.87 (适中) |
| 同版权占比 | 1/5 | 3/5 | 4/5 |
| 图片多样性 | 最高 | 最低（全宝可梦） | 中等 |

---

## 四、分析

### CLIP — 不适合风格检索

- **Same-artist cosine: 0.70**（和 ArcFace 差不多高）
- **Random cosine: 0.57**（极高！所有图片都挤在一起）
- **Δ 仅 +0.13**，在 wakatsuki_misato 上甚至为负 (−0.04)

CLIP 是图文对齐模型，不是风格区分模型。同一语义域（动漫插画）内几乎所有图片的余弦都在 0.5~0.8，**无法区分艺术家风格**。

### ArcFace — 被版权信号主导

- Same-artist cosine 最高 (0.71)，但 random 也高达 0.49
- **embedding 空间被压缩**：分类训练把所有图片往 302 个类中心挤压，导致相邻类别 (如各种宝可梦画师) 之间区分度不足
- 检索结果全是宝可梦官图变体，copyright 信号压倒一切

### Stage A — 最佳风格分离

- **Random cosine 从 0.49 暴降到 0.08** — 核心突破
- Δ 从 +0.22 提升到 **+0.60**，翻了近 3 倍
- 12/12 艺术家全部达到 Δ≥0.10
- 仅 1M 可训练参数、5 个 epoch、改动极小但效果显著

**Stage A 的核心贡献不是"拉近同艺术家"（ArcFace 已经做到了 0.71），而是"推开无关图片"（从 0.49 → 0.08）。**

---

## 五、结论

| 使用场景 | 推荐模型 | 理由 |
|---|---|---|
| 风格检索/聚类 | **Stage A** | Δ=+0.60，12/12 艺术家有效分离 |
| 版权检测 | ArcFace | 高同版权余弦 (cos>0.9) |
| 语义搜索 | CLIP | 图文对齐，跨模态 |
| 基线对比 | CLIP | Δ=+0.13，可作为"无风格区分能力"的下界 |

**Stage A (ep5) 是三模型中唯一有效学到艺术家风格区分的模型。**

---

## 六、使用方式

```python
import torch
from artstyle_encoder.encoder import ArcFaceModel

model = ArcFaceModel(num_classes=302, embedding_dim=512, arcface_s=15.0, arcface_m=0.2)
ckpt = torch.load('best_stage_a.pth', map_location='cuda')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

with torch.no_grad():
    embedding = model(image)  # (B, 512), L2 normalized
# 用余弦相似度做检索/聚类
```

---

*报告由 Claude Code 生成*
