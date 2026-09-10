# VLM 视觉风格细微差异测试

## 项目简介

本项目测试多种视觉语言模型（Vision-Language Model, VLM）识别和描述细微视觉风格差异的能力。实验以两张主体相近、但光照与色调存在细微差别的图片为输入，重点考察模型能否判断亮度、光照强度和冷暖倾向，以及能否把观察到的视觉特征转化为可供图像生成模型使用的 style prompt。

本轮实验覆盖 7 个模型：ChatGPT 5.6-sol、ChatGPT 6-Astra、Claude Sonnet 5、Gemini 3.8 flash、Qwen 3.8 max、DeepSeek Vision 和 GLM 5.3 flash。

| Image A | Image B |
| --- | --- |
| <img src="images/A.png" alt="Image A" width="300"> | <img src="images/B.png" alt="Image B" width="300"> |

人工设定的核心差异为：

- Image A 的光照更强、整体更亮；
- Image A 的色调相对更冷，Image B 整体较暗但偏暖。

## 本周完成的工作

本周围绕 VLM 对细微视觉风格的感知与表达能力，完成了以下工作：

1. 选取并整理 Image A、Image B，明确亮度和冷暖倾向的人工参考答案。
2. 设计无引导比较、属性引导比较和单图 style prompt 生成三组实验。
3. 在独立对话中测试 7 个 VLM，统一图片、提示词和回答记录方式，减少上下文与追问造成的干扰。
4. 将各模型从 Image A 中提取的 style prompt 与固定内容提示词（ Image A 的内容）组合，生成新图并进行定性对比。
5. 汇总实验数据、评分审计、生成结果和对比文档，形成可复查的实验记录。

## 实验设计与过程

### 控制原则

- 所有模型使用相同的图片和提示词；
- 所有模型的思考强度均设置为 high (或类似的，比如deepseek为深度思考)
- 每次测试均在全新的独立对话中完成；
- 不向模型透露实验真正关注的属性或预期答案；
- 仅记录模型第一次完整回答，不追问、不纠正、不要求重新检查；
- 模型回答原样保存，不进行人工改写或删减。

完整实验规则和提示词见 [`prompts.md`](prompts.md)。

### Experiment 1：无引导视觉差异比较

同时输入 Image A 和 Image B，但不提示模型关注亮度、曝光、色温等具体属性，用于测试模型能否主动发现细微风格差异。

### Experiment 2：引导式细粒度属性比较

同时输入 Image A 和 Image B，并要求模型逐项比较亮度、光照强度、冷暖倾向、高光、阴影、对比度、饱和度和光线柔和程度。该实验用于区分模型是“没有主动关注某个属性”，还是“即使得到提示也无法稳定判断”。

### Experiment 3：单图 style prompt 生成

只向模型提供 Image A，要求其分析视觉风格并生成英文 style prompt。随后将该 style prompt 与统一的 [`content_prompt.md`](content_prompt.md) 组合生成新图，观察模型能否把图像中的亮度、色彩和光照特征转化为可执行的生成指令。

## 实验结果

### Experiment 1–2 评分汇总

下表为亮度/光照强度和冷暖方向两项核心指标的评分。每项满分为 3 分，具体判分依据见 [`scoring_audit.md`](scoring_audit.md)。

| 模型 | 无引导：光照 | 无引导：冷暖 | 引导：光照 | 引导：冷暖 | 总分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ChatGPT 5.6-sol | 0 | 3 | 3 | 0 | 6/12 |
| ChatGPT 6-Astra | 1 | 3 | 0 | 3 | 7/12 |
| Claude Sonnet 5 | 3 | 0 | 3 | 0 | 6/12 |
| Gemini 3.8 flash | 1 | 1 | 3 | 0 | 5/12 |
| Qwen 3.8 max | 0 | 0 | 0 | 0 | 0/12 |
| DeepSeek Vision | 1 | 3 | 0 | 3 | 7/12 |
| GLM 5.3 flash | 3 | 1 | 2 | 3 | **9/12** |
| **合计** | **9/21** | **11/21** | **11/21** | **9/21** | **40/84** |

汇总结果显示：

- 显式属性引导将光照强度得分从 9/21 提高到 11/21，但冷暖判断从 11/21 降至 9/21；两种条件的总得分均为 20/42。因此，在当前样本上，引导提示没有带来一致的总体提升。
- 不同模型在同一属性上的判断稳定性有限。部分模型在无引导和引导条件下给出了相反方向，说明“提供更细的观察维度”不等于“得到更准确的判断”。
- GLM 5.3 flash 在本轮核心指标中取得最高分 9/12；ChatGPT 6-Astra 和 DeepSeek Vision 均为 7/12。该排名仅反映本次单组图片和当前评分规则，不能直接外推为模型的通用视觉能力排名。

### Experiment 3 定性观察

各模型生成的 style prompt 普遍抓住了 Image A 的高亮白底、冷色倾向、紫白主色、较亮阴影和动漫赛璐璐渲染等整体特征。使用固定内容提示词重新生成后，这些宏观特征大多能够保留，但不同结果在阴影深度、光照方向、落地阴影、对比度和饱和度上仍有明显差异。

这说明 VLM 生成的 style prompt 更容易传递整体色彩与画面氛围，对细微光照关系的精确控制仍不稳定。Experiment 3 目前以定性比较为主，尚未建立独立的量化评价指标。

## 结论

本周实验得到的主要结论如下：

1. 当前 VLM 能识别部分细微视觉差异，但对亮度和冷暖方向的判断尚不稳定，且模型间差异较大。
2. 属性引导能够改变模型关注的维度，但不一定提高整体准确率；提示词效果与具体属性有关。
3. 单图生成的 style prompt 可以较好概括高亮、冷色、紫白配色等宏观风格，但难以稳定复现精细的光照强度、阴影关系和对比度。
4. 现有实验只包含一组图片，结论仍属于初步观察。后续需要增加图片对、重复测试次数和量化指标，才能评估模型表现的稳定性与可泛化性。

>**根据 Experiment 3 的效果，个人觉得 ChatGPT — 6-Astra 和 Claude — Sonnet 5 的效果要好些。**

## 仓库结构

```text
VLM_style_test/
├── README.md
├── prompts.md                         # 实验规则与三组实验提示词
├── ground_truth.md                    # Image A/B 的人工参考差异
├── content_prompt.md                  # Experiment 3 使用的固定内容提示词
├── scoring_audit.md                   # Experiment 1–2 逐模型评分依据
├── results.xlsx                       # 模型信息与评分汇总
├── VLM_style_prompt_comparison.docx   # style prompt 与生成结果对比文档
├── images/
│   ├── A.png                          # 参考图 Image A
│   └── B.png                          # 对比图 Image B
├── responses/                         # 各模型的原始回答
│   ├── chatgpt_5.6-sol/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   ├── chatgpt_6-astra/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   ├── claude_sonnet-5/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   ├── gemini_3.8-flash/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   ├── qwen_3.8-max/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   ├── deepseek_vision/
│   │   ├── 01_blind.md
│   │   ├── 02_guided.md
│   │   └── 03_style_A.md
│   └── glm_5.3-flash/
│       ├── 01_blind.md
│       ├── 02_guided.md
│       └── 03_style_A.md
└── results/                           # 各 style prompt 对应的生成结果
    ├── gpt-5.6sol.png
    ├── gpt-6astra.png
    ├── claude-sonnet5.png
    ├── gemini3.8flash.png
    ├── qwen-3.8max.png
    ├── deepseek.png
    └── glm-5.3flash.png
```
