# NEO 调研:本周工作进展简报

论文本身的分析见《NEO论文调研报告.md》;本简报只记录本周实际完成的工作、当前实验状态和下一步条件。除明确标为“已实际完成”的事项外,均不构成模型实验结果。

## 一、本周完成的工作

### 1. 论文调研

完整阅读 ICLR 2026 论文《From Pixels to Words — Towards Native Vision-Language Primitives at Scale》(NEO, arXiv:2510.14979)的正文、主结果、消融实验与附录;核对官方代码仓库、评测指南与模型卡;对论文主要主张逐条做证据分级;在此基础上提出待验证假设"多图共享 H/W 原点可能形成位置捷径"及 RAC-RoPE 改进设想。完整内容见《NEO论文调研报告.md》。

### 2. 实验方案设计

形成三份层层递进的实验方案:

- **完整版(因果验证)**:20 模板 × 4 条件 × 2 相位模式 = 160 正式样本,含跨图 H/W 相位平移干预、数值不变性断言与统计检验;
- **简化筛查版**:8 模板 × 4 条件 = 32 样本,单模型、无干预(本周据此完成本地实验准备);
- **服务器版**:32 样本起步,条件满足时扩展到 80 样本,含 SSH 安全接入与服务器资源审计要求。

### 3. 筛查实验准备(`NEO_position_bias_screen/`)

- 生成固定种子 `20260824` 的合成筛查数据:8 个基础模板 × `S_A/S_X/D_A/D_X` 四条件 = 32 个双图样本(64 张 512×512 PNG);平移 96 px(3 个 32×32 块),右/左/下/上方向均衡;manifest 含全部图像 SHA-256,并生成 contact sheet 完成人工核验。重新计算的 64 个哈希均与 manifest 一致。
- 编写实际数据生成器 `generate_dataset_fallback.mjs`、待验证的服务器推理脚本 `run_eval_server.py` 和分析脚本 `analyze.py`。服务器推理脚本尚未在加载模型后端到端运行,不能称为已验证的推理实现。
- **模型推理尚未运行**,因此目前没有模型预测、准确率或行为结论。

### 4. 官方代码机制审计(本地完成主要部分)

浅克隆官方仓库 EvolvingLMMs-Lab/NEO 到 `NEO_position_bias_screen/third_party/NEO`(commit `78faae95180efd4bcdaeaafbfda34300d8c080cc`,2026-07-27),审计了 VLMEvalKit 中的 NEO 推理实现。主要结论(路径相对 `third_party/NEO/VLMEvalKit/vlmeval/vlm/neo/`):

1. **推理接口**:`model.chat(tokenizer, pixel_values, grid_hw, question, generation_config)`(`to_hf/modeling_neo_chat.py`);双图输入在官方评测包装层中由各图分别经 `load_image_native` 预处理后沿第 0 维拼接(`utils.py`)。本地 `run_eval_server.py` 按源码重写了 16 像素 patch、ImageNet 均值方差归一化和 512² → 32×32 patch 网格的路径;该实现尚未在加载后的模型上做逐张量对照,因此只能称为“设计上对齐”,不能称为“完全一致”。
2. **多图输入格式**:官方多图模板为 `Image-1: <image>\nImage-2: <image>\n` + 问题(`utils.py:110` 的 `reorganize_prompt`),与 `run_eval_server.py` 所用格式一致。
3. **每张图的 H/W 从 (0,0) 重新开始,T 跨图递增**:`to_hf/modeling_neo_chat.py:27`(`build_abs_positions_from_grid_hw` 按图重置 patch 内编号)与 `:349`(`get_thw_indexes`,同图所有视觉 token 共享同一 T)。论文描述与代码实现一致,待验证假设的前提在代码层面成立。
4. **视觉 token 网格 = grid_hw//2**:512² 图在 PEL(`to_hf/modeling_neo_vit.py:112`)中先于 32×32 全分辨率网格做 2D RoPE,再经 2×2 卷积合并,输出 16×16 = 256 个视觉 token(每 token 约 32×32 像素),行主序,与语言侧索引一致。
5. **跨图注意力是单向的**:`to_hf/modeling_qwen3.py:29` 的 `create_block_causal_mask` 以 T 索引构造掩码——同图 token 双向互看,跨图仅"后图可看前图,前图看不到后图"。多图比较实验中图像顺序可能影响结果,后续分析需注意。
6. **RoPE 通道与超参**:T 使用原 LLM 的 `q_proj/k_proj`,H/W 使用新增 `q_proj_hw/k_proj_hw`(各占 head_dim 的一半),`rope_theta_hw=1e4`(`to_hf/configuration_neo_chat.py:14`),与论文 β_T=10⁶、β_H=β_W=10⁴ 一致;注意力对拼接后的 2×head_dim 通道打分但 scale 仍取 head_dim^-0.5。

尚未完成的审计项:正式的代码审计文档;Hugging Face 模型仓库自定义代码与本地 `to_hf/` 目录的一致性比对;position IDs / mask 的可执行单元测试;以及本地预处理与官方路径的逐张量一致性检查。

### 5. 推理准备(进行中)

已开始准备主模型 `Paranioar/NEO1_0-2B-SFT`,但模型版本核对、自定义代码审阅和推理验证尚未完成。

## 二、当前实验状态

合成数据和静态代码审计已完成;模型推理、可执行 position IDs / mask 单元测试和结果分析尚未完成。当前阶段的产物用于复核实验设计与代码准备,不包含模型行为证据。

## 三、暂时干不了 / 未完成的内容

| 事项 | 状态与原因 |
|---|---|
| smoke test 与 32 样本主实验 | 未执行:模型版本核对、自定义代码审阅和推理验证尚未完成 |
| 80 样本扩展与模板级 Bootstrap | 未执行:依赖 32 样本结果满足前置条件 |
| 任何模型行为结论(G 值、准确率) | 无数据:本地与服务器均无模型输出,不得填入预期值 |
| 正式代码审计文档、position IDs 单元测试 | 未完成:静态审计结论已就绪,待结合加载后的模型验证 |
| HF 自定义代码审阅 + revision 固定 | 未完成:`trust_remote_code=True` 前必须完成;网络拉取曾中断 |
| 跨图相位平移因果干预(完整版实验) | 未实现:属筛查出现信号后的下一阶段工作 |
| Qwen2-VL 观察性对照 | 未运行:按计划本就后置于筛查信号之后 |
| `EXPERIMENT_REPORT.md` 数据表述修正 | 已修正:位移后目标框距边缘最小约 28 px;该事实不影响 96 px 平移与方向平衡,但需要在后续版本中加入边缘距离平衡检查 |

## 四、下一步

1. 先完成模型自定义代码审阅、revision 固定、position IDs / mask 单元测试和预处理对照;均通过后,再执行覆盖四条件的 4 个 smoke test(计入正式样本),并完成 32 样本主实验与 `analyze.py`;
2. 确认官方上游快照与模型自定义代码的版本对应关系,将静态审计整理为代码审计文档;
3. 在启用 `trust_remote_code=True` 前完成模型仓库自定义 Python 文件审阅并固定 revision;
4. 32 样本满足扩展条件(全部成功、无效输出 ≤2、总准确率 ≥70%、显存稳定)时,增加 12 个模板扩至 80 样本并做 10,000 次模板级 Bootstrap;
5. 若筛查出现坐标—身份一致性信号,再实施完整版方案中的跨图 H/W 相位平移因果干预(及可选 Qwen2-VL 对照)。
