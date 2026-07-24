# VLM 调研周报：EasyRef 论文阅读、分析与总结

> 论文：**EasyRef: Omni-Generalized Group Image Reference for Diffusion Models via Multimodal LLM**  
> 作者：Zhuofan Zong, Dongzhi Jiang, Bingqi Ma, Guanglu Song, Hao Shao, Dazhong Shen, Yu Liu, Hongsheng Li  
> 论文地址：<https://arxiv.org/abs/2412.09618>  
> 项目主页：<https://easyref-gen.github.io/>  
> 官方代码：<https://github.com/TempleX98/EasyRef>  
> 调研报告撰写人：刘宇昊

---

## 目录

- [一、本周工作概要](#一本周工作概要)
- [二、EasyRef 要解决的问题](#二easyref-要解决的问题)
- [三、EasyRef 如何使用 VLM](#三easyref-如何使用-vlm)
- [四、训练方法与实验结果](#四训练方法与实验结果)
- [五、对论文的理解与判断](#五对论文的理解与判断)
- [参考文献](#参考文献)

---

## 一、本周工作概要

前一阶段，我主要梳理了视觉语言模型（Vision-Language Model，VLM）的基本概念、典型架构和代表性模型，并重点了解了 Qwen3-VL。本周我继续调研 VLM，但把关注点从常见的图像问答、OCR 和文档理解，转向了 VLM 在图像生成系统中的作用。

围绕论文 EasyRef，我本周主要完成了以下工作：

1. 阅读论文正文和补充材料，梳理研究问题、模型结构和训练过程；
2. 对照官方项目主页和代码仓库，确认基础模型、开源情况和训练需求；
3. 分析 Qwen2-VL 在系统中承担的具体作用；
4. 整理 EasyRef 与 IP-Adapter、LoRA 等方法的区别；
5. 阅读主要实验和消融实验，判断论文结论是否得到了充分支持。

本周对 EasyRef 的工作以文献阅读和公开资料核验为主，尚未进行独立复现实验。因此，报告中的实验数据来自原论文，关于方法合理性的内容则是我在阅读论文和开源资料后得到的判断。

这次调研让我看到了一种不同于视觉问答的 VLM 使用方式：**VLM 不一定直接输出文字，也可以先理解多张参考图共同表达了什么，再把内部特征交给扩散模型生成图片。**

---

## 二、EasyRef 要解决的问题

EasyRef 研究的是多参考图像生成。它接收多张相互关联的参考图片和一段文本提示词，生成一张既保留参考图共同特征、又符合新场景描述的图片。

例如，输入同一个人的多张照片和“一位女士正在骑马”，模型需要生成这个人骑马的新图片；输入多张具有相同画风的作品，模型则需要按照该风格生成新的内容。

多张参考图可以帮助模型区分两类信息：

- 人物身份、角色外观和绘画风格等稳定信息；
- 背景、姿态、光照和构图等偶然信息。

现有方法主要存在以下问题：

| 方法 | 基本思路 | 主要局限 |
|---|---|---|
| IP-Adapter | 提取参考图的 CLIP 特征，再注入扩散模型 | 多图输入时通常只是对各图特征求平均，图片之间缺少交互 |
| LoRA | 用一组参考图微调扩散模型 | 每换一个人物或风格都需要重新训练 |

CLIP 是 Contrastive Language-Image Pre-training 的缩写，即“对比式语言—图像预训练”。它可以把图片编码为特征向量，但如果先独立编码每张图，再直接求平均，模型并没有真正比较这些图片，也不知道哪些内容才是多张图共有的部分。

EasyRef 因此提出：利用多模态大语言模型的多图理解和指令遵循能力，让参考图先在同一上下文中发生信息交互，再提取共同特征。这样既比简单平均更灵活，又不需要像 LoRA 一样为每组新图片重新微调。

---

## 三、EasyRef 如何使用 VLM

### 3.1 整体流程

EasyRef 使用 **Qwen2-VL-2B** 联合读取多张参考图和文本，把共同视觉信息压缩为 64 个参考 Token，再通过适配器将这些信息注入 **Stable Diffusion XL（SDXL）**。最终图片仍然由 SDXL 生成。

```mermaid
flowchart TD
    A["多张参考图"] --> B["Qwen2-VL 视觉编码器"]
    B --> D["Qwen2-VL 联合建模"]
    C["系统指令 + 用户提示词"] --> D
    D --> E["64 个参考 Token"]
    E --> F["条件投影器"]
    F --> G["SDXL 图像条件分支"]
    C --> H["SDXL 文本条件分支"]
    H --> G
    G --> I["生成图片"]
```

这里的 Token 可以理解为模型处理信息时使用的基本向量单位。文字会被转换为文本 Token，图片会被转换为视觉 Token，EasyRef 新增的参考 Token 则负责汇总多张图片中的共同信息。

### 3.2 VLM 负责理解，而不是直接画图

常规使用 Qwen2-VL 时，模型会接收图片和问题，然后生成文字回答。EasyRef 不使用它最终生成的文字，而是读取模型内部的隐藏特征：

```text
常规 Qwen2-VL：
图片 + 问题 → Qwen2-VL → 文字回答

EasyRef：
多张参考图 + 生成指令 → Qwen2-VL → 隐藏特征 → SDXL → 图片
```

多张参考图的视觉 Token 与文本 Token 被放入同一个上下文。Transformer 的自注意力机制允许不同图片之间交换信息，因此模型可以比较哪些面部特征、颜色、线条和纹理反复出现，哪些背景或姿态只属于某一张图片。

这也是 EasyRef 使用 VLM 的关键：它不是按照固定公式平均多张图片，而是让模型根据图片内容和文本指令学习怎样聚合。

### 3.3 指令与参考 Token

论文会给 Qwen2-VL 一条系统指令，大意是：

> 生成一个与参考图接近的场景，并捕捉提示词描述的核心内容和细节。

这条指令告诉模型既要关注参考图的共同内容，也要考虑用户希望生成的新场景。论文的消融实验显示，去掉指令或用户提示词后，生成效果会变差，说明预训练 VLM 的指令遵循能力确实发挥了作用。

如果把全部视觉 Token 直接传给 SDXL，参考图越多，计算成本就越高。EasyRef 因此在 Qwen2-VL 的最后一层加入 64 个可学习参考 Token，用它们从长上下文中收集最重要的共同特征。

无论输入多少张图片，最终传给 SDXL 的图像条件都保持为 64 个 Token。这既控制了扩散模型的计算量，也形成了一个固定长度的多图表示。

### 3.4 将 VLM 特征注入 SDXL

SDXL 原本主要通过交叉注意力读取文本条件。EasyRef 参考 IP-Adapter，在原有文本条件分支旁增加了一条图像条件分支：

- 文本条件说明希望生成什么场景；
- 图像条件说明人物、角色或风格应该接近什么；
- 两类条件共同参与 U-Net 的逐步去噪。

因此，EasyRef 没有提出新的基础 VLM 或扩散主干，而是设计了一种 VLM 与扩散模型之间的连接和训练方式。

论文还使用 **Qwen2-VL-7B** 为收集到的训练图片自动生成简短描述。Qwen2-VL-2B 是系统中的核心条件编码器，Qwen2-VL-7B 则用于辅助构建训练数据，两者作用不同。

---

## 四、训练方法与实验结果

### 4.1 三阶段训练

EasyRef 采用渐进式训练方案：

| 阶段 | 主要目标 | 使用的数据 |
|---|---|---|
| 对齐预训练 | 让 Qwen2-VL 的视觉特征能够被 SDXL 使用 | 约 1300 万高质量图文对 |
| 单参考图微调 | 增强细节感知和人物身份保持 | 额外加入约 400 万真人图片和人脸裁剪 |
| 多参考图微调 | 学习一组图片中的共同元素 | 约 891 万张图片，组成 1,075,378 个图像组 |

在多参考图训练中，一张图片被选为生成目标，同组其他图片作为参考。参考图会被随机打乱和截断，使模型适应不同顺序和不同数量的输入。

### 4.2 MRBench

作者还构建了多参考图像生成基准 MRBench，覆盖名人、虚构角色、绘画风格和常见物体。

| 项目 | 数量 |
|---|---:|
| 收集的图片 | 8,912,439 |
| 图像组 | 1,075,378 |
| 每组图片数 | 2～28 |
| held-out 图像组 | 60 |
| held-out 图片 | 487 |
| held-in 测试图像组 | 300 |
| held-in 测试样本 | 2,063 |

held-in 表示测试数据与训练分布相关；held-out 表示这些图像组没有在训练中出现，主要用于检查模型面对新人物、新角色或新风格时的表现。

### 4.3 多参考图像生成结果

论文使用 CLIP-I、CLIP-T 和 DINO-I 三个指标，分别评价图像一致性、文本匹配程度和视觉特征相似度。这些指标越高越好。

#### held-in 结果

| 方法 | CLIP-I ↑ | CLIP-T ↑ | DINO-I ↑ |
|---|---:|---:|---:|
| LoRA | 0.831 | 0.715 | 0.654 |
| IP-Adapter-SDXL | 0.768 | 0.632 | 0.527 |
| **EasyRef** | **0.843** | **0.726** | **0.672** |

#### held-out 结果

| 方法 | CLIP-I ↑ | CLIP-T ↑ | DINO-I ↑ |
|---|---:|---:|---:|
| IP-Adapter-SDXL | 0.795 | 0.645 | 0.579 |
| **EasyRef** | **0.833** | **0.709** | **0.614** |

EasyRef 在两组测试中都取得了更高结果。在 held-in 测试中，它相比 LoRA 的提升并不大，但不需要为每组参考图单独微调；在 held-out 测试中，它也明显优于对多图特征直接求平均的 IP-Adapter。

原表将 LoRA 在 held-out 测试中的结果写为 “failed”。这不是指 LoRA 无法生成图像，而是 LoRA 本来就需要针对新参考组进行微调，因此不能直接完成“不进行测试时微调”的零样本推理。

### 4.4 聚合方式消融

论文还比较了不同的参考信息聚合方式：

| 聚合方式 | 平均 Token 数 | CLIP-I ↑ | CLIP-T ↑ | DINO-I ↑ |
|---|---:|---:|---:|---:|
| 平均 VLM 表示 | 64 | 0.818 | 0.688 | 0.584 |
| 拼接 VLM 表示 | 354 | 0.821 | 0.692 | 0.579 |
| **EasyRef 学习式聚合** | **64** | **0.833** | **0.709** | **0.614** |

这组实验较直接地支持了论文的核心设计。简单平均的效果较差，直接拼接又会明显增加条件长度；EasyRef 在保持 64 个 Token 的情况下获得了更好的结果。

不过，参考图数量也不是越多越好。论文显示，在训练中常见的范围内增加参考图通常有帮助，但超过约 16 张后性能开始下降，推理延迟也会继续增加。因此，论文所说的“任意数量参考图”更准确地理解为模型接口能够接收不同数量的图片，而不是数量真正不受限制。

---

## 五、对论文的理解与判断

阅读后，我认为 EasyRef 的总体思路是合理的。

首先，多张参考图确实能够提供比单图更稳定的信息，而独立编码后求平均无法充分建模图片之间的关系。Qwen2-VL 原本就具备多图理解和指令遵循能力，用它来比较参考图并提取共同内容，与任务比较匹配。

其次，VLM 和扩散模型的分工也比较清楚：Qwen2-VL 负责理解语义，SDXL 负责生成图像。固定参考 Token 的消融实验进一步说明，学习式聚合既减少了条件长度，也优于平均和拼接。

我认为 EasyRef 真正完成的工作主要包括：

1. 把多参考图中的共同特征提取转化为 VLM 的多图联合理解问题；
2. 训练出一个面对新参考图组时不需要再次微调的条件编码器；
3. 通过固定参考 Token 和交叉注意力适配器，把多图信息接入 SDXL；
4. 构建 MRBench，用于评价多参考图像生成。

不过，论文中的一些表述需要放在具体条件下理解。

| 论文表述 | 更准确的理解 |
|---|---|
| 零样本 | 新参考图组在推理时不需要再次微调，但 EasyRef 本身经过了大规模训练 |
| 任意数量参考图 | 接口支持不同数量，但超过训练常见范围后性能会下降 |
| 任意宽高比 | 支持可变形状输入，不代表可以无损处理任意高分辨率图片 |
| 即插即用 | 用户不必为每组图片训练 LoRA，但仍需 Qwen2-VL、SDXL 和 EasyRef 专用权重 |
| 通用模型 | 同一模型能处理身份、角色和风格，不代表已经适配所有扩散模型和所有领域 |

MRBench 也是作者自行构建的基准，held-out 只有 60 个图像组、487 张图片；训练数据还包含未完全公开的内部数据。官方代码说明，多参考训练使用了 64 张 H800 80GB GPU。因此，使用公开权重进行推理验证是可行的，但从头完整复现训练对个人或小团队并不容易。

此外，MoMA 等同期工作也已经尝试使用多模态大语言模型辅助个性化图像生成。EasyRef 更准确的创新点不是第一次把 MLLM 接入扩散模型，而是把这种思路扩展到多参考图，让图片在同一上下文中联合建模，并形成固定长度的图像组表示。

综合来看，我的结论是：

> **EasyRef 提出了一个逻辑清楚、实验上有效的多参考图像生成方案。它较好地证明了 VLM 联合建模优于简单平均，但尚未证明对任意参考数量、任意领域和任意扩散模型都能稳定工作。**

---


## 参考文献

[1] Zong, Z. et al. *EasyRef: Omni-Generalized Group Image Reference for Diffusion Models via Multimodal LLM*. arXiv:2412.09618, 2024.  
<https://arxiv.org/abs/2412.09618>

[2] EasyRef Project Page.  
<https://easyref-gen.github.io/>

[3] TempleX98. *EasyRef Official Repository*. GitHub.  
<https://github.com/TempleX98/EasyRef>

[4] *EasyRef: Omni-Generalized Group Image Reference for Diffusion Models via Multimodal LLM*. ICML 2025, OpenReview.  
<https://openreview.net/forum?id=GNTmqRTpzr>

[5] Wang, P. et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*. arXiv:2409.12191, 2024.  
<https://arxiv.org/abs/2409.12191>

[6] Podell, D. et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*. arXiv:2307.01952, 2023.  
<https://arxiv.org/abs/2307.01952>

[7] Ye, H. et al. *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*. arXiv:2308.06721, 2023.  
<https://arxiv.org/abs/2308.06721>

[8] Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685, 2021.  
<https://arxiv.org/abs/2106.09685>

[9] Song, K. et al. *MoMA: Multimodal LLM Adapter for Fast Personalized Image Generation*. ECCV 2024.  
<https://arxiv.org/abs/2404.05674>
