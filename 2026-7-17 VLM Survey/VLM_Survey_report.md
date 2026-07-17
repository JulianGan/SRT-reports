## 一、本周工作概要

本周我围绕视觉语言模型（Vision-Language Model，VLM）进行了系统性调研，主要完成了以下工作：

1. **梳理 VLM 的基本概念和典型架构**：重点理解视觉编码器、视觉—语言连接模块和大语言模型骨干之间的作用关系，并梳理从图文对齐模型到生成式多模态大模型的发展路线。
2. **重点研究 Qwen3-VL**：阅读 Qwen3-VL 技术报告与官方代码仓库，分析其模型家族、训练流程和三项主要架构更新，即 Interleaved-MRoPE、DeepStack 和文本时间戳对齐。
3. **对比代表性 VLM**：从架构、能力、开放程度和适用场景等角度，对 CLIP、Flamingo、LLaVA-OneVision、InternVL3、DeepSeek-VL2、Gemma 3、Phi-4-Multimodal、Molmo2、Pixtral Large 以及部分闭源模型进行了整理。

>**由于我本周在上小学期比较忙，所以本周工作以文献调研为主，尚未完成自主实验,文中的技术描述主要依据模型官方技术报告、论文和项目文档。预期于下周进行对部分模型的图片测试。**
---

## 二、VLM 简要介绍

### 2.1 什么是 VLM

视觉语言模型是一类能够联合处理视觉信息和自然语言的多模态模型。其输入可以包括图片、视频、文档截图和文字问题，输出通常为自然语言回答，也可以进一步输出目标框、坐标、操作步骤或工具调用指令。

从范围上看，VLM 可以分为两类：

- **图文表征与对齐模型**：例如 CLIP，将图片和文字映射到同一个向量空间，主要用于图文检索、零样本分类等任务。
- **生成式视觉语言模型**：例如 Qwen3-VL、LLaVA-OneVision 和 InternVL3，在理解视觉内容后，由大语言模型直接生成回答。此类模型也常被称为多模态大语言模型（Multimodal Large Language Model，MLLM）。

VLM 与纯文本 LLM 的主要区别如下：

| 维度 | 纯文本 LLM | 生成式 VLM |
|---|---|---|
| 输入 | 文本 Token | 文本 Token + 视觉 Token |
| 核心能力 | 语言理解、推理与生成 | 视觉感知 + 语言理解 + 跨模态推理 |
| 典型任务 | 问答、翻译、代码生成 | 图像问答、OCR、图表理解、视频理解、视觉定位 |
| 代表模型 | Qwen、Llama 等 | Qwen3-VL、InternVL3、LLaVA-OneVision 等 |

需要注意的是，“支持多模态”并不意味着所有模型都支持相同的输入和输出形式。有的模型只接受图片并输出文字，有的模型还支持视频、音频或语音生成，具体能力取决于模型版本和接口设计。

### 2.2 典型生成式 VLM 架构

目前许多开源生成式 VLM 采用如下三模块结构：

```text
图片或视频
    ↓
视觉编码器（Vision Encoder）
    ↓
视觉特征
    ↓
视觉—语言连接模块（Projector / Merger / Adapter）
    ↓
视觉 Token
    ↓
大语言模型骨干（LLM Backbone）
    ↓
文字回答、坐标或工具调用
```

#### 1. 视觉编码器

视觉编码器负责将像素转换为特征向量，常见实现包括 CLIP、SigLIP、SigLIP-2 和 InternViT。对于图片，视觉编码器通常先将图片切分为多个 Patch，再通过 Vision Transformer（ViT）提取视觉特征。

#### 2. 视觉—语言连接模块

视觉编码器输出的特征维度与语言模型的隐藏维度通常不同，因此需要连接模块进行投影、压缩和对齐。常见方案包括：

- MLP 投影器：结构简单，LLaVA 和 Qwen3-VL 等模型均使用了此类方案；
- Q-Former：BLIP-2 使用可学习查询从视觉特征中提取信息；
- Perceiver Resampler 与交叉注意力：Flamingo 将压缩后的视觉特征注入语言模型；
- Pixel Shuffle 或视觉 Token 压缩：用于减少视觉 Token 数量和计算量。

#### 3. 大语言模型骨干

语言模型接收文字 Token 和视觉 Token，并完成上下文建模与自回归生成。开源模型通常复用已有 LLM 骨干，例如 Qwen、DeepSeekMoE、Gemma 等；闭源模型的具体骨干和视觉接口通常没有完整公开。

### 2.3 VLM 技术路线演进

为便于理解，本文从**架构连接方式、训练方式和输出模态**三个角度，对 VLM 的发展路线作如下归纳。该划分是本文用于汇报的总结，并不是学术界唯一统一的“代际标准”。

#### 路线一：图文双编码器对齐

代表模型为 CLIP。图片和文字分别经过两个编码器，被映射到共享向量空间，再通过对比学习拉近匹配图文、拉远不匹配图文。

该路线适合检索和分类，但模型本身通常不能像聊天模型一样生成详细回答。

#### 路线二：连接已有视觉模型与语言模型

Flamingo 和 BLIP-2 是典型代表。它们保留预训练视觉模型和语言模型，通过 Perceiver Resampler、Q-Former 或交叉注意力模块建立连接，降低从零训练多模态模型的成本。


#### 路线三：视觉编码器 + 投影器 + LLM

LLaVA 系列、Qwen3-VL、DeepSeek-VL2 和许多开源 VLM 属于这一大类。该路线结构清晰、工程复用性强，已经成为开源生成式 VLM 的重要范式。

#### 路线四：原生多模态预训练与全模态统一

1. **训练层面的原生多模态**：模型从预训练阶段就同时使用纯文本和多模态数据联合学习。InternVL3 将其称为 Native Multimodal Pre-training，但模型仍然可以保留独立视觉编码器。
2. **端到端或统一模型层面的原生多模态**：模型在统一训练框架中联合处理文字、图片、音频和视频。GPT-4o 官方将其描述为端到端多模态模型，但其具体内部结构没有完整公开。

更进一步的方向是“任意模态输入到任意模态输出”。例如 Qwen3-Omni 采用 Thinker–Talker MoE 架构，可处理文本、图片、音频和视频，并生成文本或实时语音。

---

## 三、Qwen3-VL 分析

Qwen3-VL 是 Qwen 团队于 2025 年发布的新一代视觉语言模型系列。技术报告表明，它继续采用“视觉编码器 + MLP 视觉—语言连接器 + Qwen3 LLM”的三模块架构，并在视觉细节融合、时空位置编码和视频时间表示方面进行了重点改进。

### 3.1 模型家族

Qwen3-VL 包含 Dense（稠密）和 MoE（Mixture of Experts，混合专家）两类模型，并提供 Instruct 与 Thinking 变体。

| 模型 | 架构 | 名义总参数 | 每 Token 激活参数 | 官方发布时间 |
|---|---|---:|---:|---|
| Qwen3-VL-2B | Dense | 2B | 2B | 2025-10-21 |
| Qwen3-VL-4B | Dense | 4B | 4B | 2025-10-15 |
| Qwen3-VL-8B | Dense | 8B | 8B | 2025-10-15 |
| Qwen3-VL-30B-A3B | MoE | 30B | 约 3B | 2025-10-04 |
| Qwen3-VL-32B | Dense | 32B | 32B | 2025-10-21 |
| Qwen3-VL-235B-A22B | MoE | 235B | 约 22B | 2025-09-23 |

其中：

- **Dense**：每次前向计算通常使用全部模型参数；
- **MoE**：每个 Token 只路由到部分专家，因此计算量与激活参数有关；
- **Instruct**：偏向直接、快速地按照指令回答；
- **Thinking**：针对复杂推理任务进行训练，通常会使用更多推理 Token。

MoE 的优势主要是降低每个 Token 的计算量，但不能把“激活参数量”直接当作“需要存储的参数量”。例如 30B-A3B 每个 Token 只激活约 3B 参数，但部署时仍需要保存约 30B 的专家权重，除非使用 CPU Offload、多卡切分等方式。

### 3.2 基础架构

Qwen3-VL 的三个主要模块为：

1. **视觉编码器**：采用 SigLIP-2 架构。较大模型默认使用 SigLIP2-SO-400M，2B 和 4B 等较小模型使用 SigLIP2-Large。模型支持动态、原生比例的视觉输入，并结合 2D-RoPE 与位置嵌入插值处理不同分辨率。
2. **视觉—语言连接器**：使用两层 MLP，将视觉编码器中相邻的 \(2\times2\) 视觉特征压缩为一个视觉 Token，并映射到 LLM 的隐藏维度。
3. **语言模型骨干**：采用 Qwen3 系列的 Dense 或 MoE 骨干，原生支持 256K 上下文，并可通过 YaRN 等方案扩展到更长上下文。

### 3.3 三项主要架构更新

#### 3.3.1 Interleaved-MRoPE

MRoPE（Multimodal Rotary Position Embedding）用于同时描述多模态输入中的时间、高度和宽度位置，即 \(t/h/w\) 三个维度。

Qwen2.5-VL 将不同的频率区间分块分配给 \(t/h/w\)，这会造成不同坐标轴获得的频谱不均衡。Qwen3-VL 采用 Interleaved-MRoPE，将三个维度交错分布到低频和高频区间，使各个时空轴都能获得更加均衡的位置表示，从而提升长视频中的远距离时序建模能力。

#### 3.3.2 DeepStack

传统 VLM 常只使用视觉编码器最后一层输出，容易损失浅层纹理和中层结构信息。Qwen3-VL 从视觉编码器三个不同层级提取特征，分别经过专用视觉—语言连接模块，再注入 LLM 的前几层隐藏状态。

其意义在于：

- 浅层特征保留边缘、纹理和细小文字；
- 中层特征包含局部结构和对象部件；
- 深层特征包含更抽象的视觉语义。

因此，DeepStack 有助于提高精细视觉感知、OCR、图表与文档理解能力，同时不会通过简单堆叠大量视觉 Token 来额外增加上下文长度。

#### 3.3.3 文本时间戳对齐

Qwen2.5-VL 主要依赖位置编码传递绝对时间。对于长视频，大而稀疏的时间位置编号会增加学习难度。

Qwen3-VL 改为在视频帧组前加入显式文本时间戳，例如：

```text
<3.0 seconds>
01:30:00
```

这种方式使模型可以直接把视频事件与人类可读时间联系起来，更适合视频定位、密集描述和按时间检索等任务。

官方资料强调其支持秒级索引和更精确的时间定位。实际定位精度仍会受到抽帧率、视频长度、输入分辨率和任务设置等因素影响。

### 3.4 训练流程

Qwen3-VL 的预训练主要分为四个阶段：

| 阶段 | 主要目标 | 可训练模块 | 上下文长度 |
|---|---|---|---:|
| S0 | 视觉—语言初始对齐 | 只训练连接器 | 8K |
| S1 | 多模态预训练 | 全参数训练 | 8K |
| S2 | 长上下文预训练 | 全参数训练 | 32K |
| S3 | 超长上下文适配 | 全参数训练 | 256K |

S0 阶段冻结视觉编码器与 LLM，只训练连接器；后续阶段解冻全部模块，并逐步增加视频、长文档和 Agent 类数据。后训练阶段进一步使用监督微调、知识蒸馏和强化学习。

### 3.5 主要能力

Qwen3-VL 官方重点展示了以下能力：

- 单图片、多图片和视频理解；
- OCR、文档解析和跨页长文档问答；
- 图表、数学和 STEM 多模态推理；
- 2D 目标框、点定位、计数和 3D Grounding；
- 长视频理解与显式时间定位；
- 网页、桌面和移动端 GUI 理解；
- 根据截图或视频生成 HTML、CSS、JavaScript 等代码。

官方仓库说明其 OCR 覆盖从前代的 10 种扩展到 32 种语言。模型原生上下文为 256K，可扩展至 1M；“可处理小时级视频”依赖扩展上下文、抽帧率和视觉 Token 预算，不能简单理解为所有部署配置都固定支持两小时视频。

### 3.6 部署资源分析

模型权重的理论存储量可以粗略估算为：

```text
权重存储量 ≈ 参数数量 × 每个参数占用字节数
```

- FP16/BF16：约 2 字节/参数；
- Int8：理论约 1 字节/参数；
- Int4：理论约 0.5 字节/参数。

| 模型 | FP16/BF16 权重理论量级 | Int8 理论量级 | Int4 理论量级 |
|---|---:|---:|---:|
| Qwen3-VL-2B | 约 4 GB | 约 2 GB | 约 1 GB |
| Qwen3-VL-4B | 约 8 GB | 约 4 GB | 约 2 GB |
| Qwen3-VL-8B | 约 16 GB | 约 8 GB | 约 4 GB |
| Qwen3-VL-30B-A3B | 约 60 GB | 约 30 GB | 约 15 GB |
| Qwen3-VL-32B | 约 64 GB | 约 32 GB | 约 16 GB |
| Qwen3-VL-235B-A22B | 约 470 GB | 约 235 GB | 约 118 GB |

以上只是按模型名称中的参数量进行的**理论权重估算**。实际推理通常需要更多空间，还要考虑：

- 视觉编码器及连接模块；
- 量化比例因子与元数据；
- KV Cache；
- 中间激活值和推理框架缓冲区；
- 图片分辨率、视频帧数、Batch Size 和上下文长度。

因此，不能因为 30B-A3B 只激活约 3B 参数，就认为 FP16 模型只需要约 6～10 GB 显存。个人设备初次复现更适合从 2B、4B 或量化后的 8B 模型开始。官方仓库提供 Transformers、vLLM 和 SGLang 等推理方式。

---

## 四、代表性 VLM 架构与能力对比

下表侧重比较“模型如何接入视觉信息”和“适合解决什么问题”。对于闭源模型，只记录官方公开能力；未公开的内部结构不作推测。

| 模型 | 开放程度 | 架构或视觉连接方式 | 代表性能力与特点 |
|---|---|---|---|
| **CLIP** | 论文与多种权重公开 | 图像编码器与文本编码器双塔，对比学习 | 图文检索、零样本分类；不属于生成式聊天 VLM |
| **Flamingo** | 架构公开，原始完整模型未开放 | 视觉编码器 + Perceiver Resampler + 门控交叉注意力 + LLM | 支持图文交错上下文和少样本视觉任务 |
| **LLaVA-OneVision（2024）** | 开源/开放权重 | 视觉编码器 + MLP 投影器 + LLM | 单图、多图和视频理解；结构简洁，便于复现 |
| **Qwen3-VL** | Apache 2.0 | SigLIP-2 + 两层 MLP Merger + Qwen3；加入 DeepStack | OCR、文档、空间定位、长视频、GUI Agent、多模态代码生成 |
| **InternVL3** | 开放权重与研究资源 | InternViT + 连接器 + LLM；采用原生多模态预训练 | 综合视觉推理、GUI、工业图像和 3D 感知 |
| **DeepSeek-VL2** | 代码与权重公开 | 动态切图 + 视觉连接模块 + DeepSeekMoE；语言侧使用 MLA | 高分辨率图像、OCR、文档、表格、图表与视觉定位 |
| **Gemma 3** | 开放权重，遵循 Gemma 使用条款 | 约 400M SigLIP 编码器，将图片压缩为固定 256 个软 Token，再输入 Gemma Decoder | 图像理解、文档与多语言任务；4B/12B/27B 支持视觉，1B 为文本模型 |
| **Phi-4-Multimodal** | 开放权重 | 在 Phi-4-mini 基础上接入视觉与音频模块，通过模态专用 LoRA 和路由器协调 | 文本、图片、语音/音频联合输入，模型规模较紧凑 |
| **Molmo2** | 开放权重、数据和训练方案 | 强调开放训练数据、视觉 Token 双向注意力及视频训练方案 | 视频理解、计数、指向与像素级跟踪，开放研究价值较高 |
| **Pixtral Large** | 开放权重，研究/商业许可证不同 | 1B 视觉编码器 + 123B 多模态 Decoder | 文档、图表与多图片理解；已被 Mistral 标记为停止维护，适合作为历史代表 |
| **GPT-4o** | 闭源 | 官方称文本、视觉与音频端到端训练，内部模块未完整公开 | 通用图像、音频和实时交互能力；具体能力随产品/API 版本变化 |
| **Claude 系列** | 闭源 | 视觉架构未公开 | 图片、截图和文档理解能力较强；具体上下文与输入限制取决于模型版本 |
| **Gemini 系列** | 闭源 | 官方强调原生多模态，内部实现未完整公开 | 可处理文本、图片、音频和视频的不同组合；能力依赖具体版本 |

### 4.1 架构层面的主要差异

#### 1. 双编码器与生成式模型

CLIP 通过图文向量相似度工作，适合检索与分类；Qwen3-VL、LLaVA 和 InternVL3 则把视觉信息转换成 Token，交给 LLM 生成长文本答案。

#### 2. 投影器与交叉注意力

- MLP 投影器结构简单，训练和部署成本相对较低；
- Q-Former、Perceiver Resampler 和交叉注意力能够更主动地筛选或读取视觉信息，但结构更复杂；
- DeepStack 等方法尝试解决只使用视觉编码器最后一层而造成的细节损失问题。

#### 3. Dense 与 MoE

Dense 模型每个 Token 通常使用全部参数；MoE 模型只激活部分专家，因此能够在维持大参数容量的同时降低单 Token 计算量。不过 MoE 仍然需要保存大量总权重，并对显存、内存带宽和多卡通信提出要求。

#### 4. “原生多模态”需要区分训练与结构

InternVL3 虽采用视觉编码器和 LLM 的模块化结构，但从预训练阶段就联合学习纯文本与多模态数据，因此其“原生多模态”主要指训练范式。闭源模型即使被称为原生多模态，也不能据此直接推断其一定取消独立视觉前端。

### 4.2 能力层面的主要差异

- **OCR 与文档理解**：Qwen3-VL、DeepSeek-VL2、Gemma 3 和 Pixtral 等模型均将文档、图表和高分辨率视觉输入作为重要方向。
- **视频理解**：Qwen3-VL 强调长上下文与时间戳对齐；LLaVA-OneVision 强调图像能力向视频迁移；Molmo2 进一步强调视频中的指向和目标跟踪。
- **空间定位**：Qwen3-VL 支持框、点和 3D Grounding；Molmo2 强调图片与视频中的 Pointing/Tracking。
- **音频能力**：Phi-4-Multimodal、Qwen3-Omni 以及部分闭源模型支持音频输入；传统 VLM 通常只处理视觉与文字。
- **Agent 能力**：Qwen3-VL 和 InternVL3 将 GUI 识别、工具使用与操作规划作为重要训练和应用方向。
- **开放程度**：开放权重并不等于完全开源。Molmo2 进一步开放数据与训练方案；Gemma 3 和 Pixtral Large 则受到各自使用条款约束；闭源模型仅通过产品或 API 使用。

### 4.3 对公开基准分数的看法

MMMU、MathVista、OCRBench、DocVQA、ChartQA 和 Video-MME 等基准可以反映不同能力，但不同报告的测试条件可能不同，包括：

- Instruct 或 Thinking 模式；
- Zero-shot、Few-shot 或工具调用；
- 图片分辨率、抽帧率和最大视觉 Token；
- 提示词模板、采样参数与答案解析方式；
- 模型发布日期和 API 版本。

因此，不应把不同论文和社区汇总中的数字直接拼成一张表，再简单判断“谁最好”。本报告保留官方论文的定性结论，但不使用来源不明或未核实的区间分数。后续对比应通过统一测试集和统一推理设置完成。

---


## 五、下一步计划

1. 在本地优先跑通 Qwen3-VL-2B 或 4B，并完成图片问答、OCR 和文档理解示例。
2. 再部署一个不同技术路线的开源模型，例如 InternVL3 或 Gemma 3，建立统一推理接口。
3. 完成小规模图片评测，保存输入、输出、耗时和评分结果。
4. 整理典型成功案例、失败案例和视觉幻觉案例。
5. 在下一版报告中补充实测结果、资源消耗和误差分析。

---

## 参考文献

[1] Radford, A. et al. Learning Transferable Visual Models From Natural Language Supervision. arXiv:2103.00020, 2021.

[2] Alayrac, J.-B. et al. Flamingo: a Visual Language Model for Few-Shot Learning. arXiv:2204.14198, 2022.

[3] Li, J. et al. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. arXiv:2301.12597, 2023.

[4] Li, B. et al. LLaVA-OneVision: Easy Visual Task Transfer. arXiv:2408.03326, 2024.

[5] Bai, S. et al. Qwen3-VL Technical Report. arXiv:2511.21631, 2025.

[6] Qwen Team. Qwen3-VL Official Repository. GitHub, 2025.

[7] Zhu, J. et al. InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. arXiv:2504.10479, 2025.

[8] Wu, Z. et al. DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding. arXiv:2412.10302, 2024.

[9] Gemma Team. Gemma 3 Technical Report. arXiv:2503.19786, 2025.

[10] Microsoft. Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs. arXiv:2503.01743, 2025.

[11] Clark, C. et al. Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding. arXiv:2601.10611, 2026.

[12] Mistral AI. Pixtral Large. 2024.