# SliderEdit 工作总结

## 1. 完成 300 步 PPS / STLoRA 训练

- 平台：ModelScope Notebook，AMD ROCm，单卡约 192 GiB 显存。官方标注收敛400步，推荐步数2000步(需要40个小时，目前无法完成)
- 基础模型：本地 `FLUX.1-Kontext-dev`。
- 方法：SliderEdit 的 PPS 抑制训练与 STLoRA。
- 训练步数：300。
- 总耗时：约 6 小时 1 分 36 秒。
- 最终日志 loss：0.00172。
- 学习率：5e-5。
- 训练过程中未出现 OOM、NaN 或 traceback。
- 已保存 `checkpoint-300/selective_lora.pt`。

## 2. 完成训练结束时的内置验证

- 共 3 组验证样例。
- 每组遍历 3×3 个 slider 组合，共 9 次推理。
- 总计 27 次推理，每次 28 个去噪步骤。
- 验证耗时约 26 分 53 秒。
- 结果中观察到较清晰的大笑、卷发和伤心控制效果。
- 主观判断：300 步训练效果已经较好，因此暂未直接续训到 400 步。

## 3. 完成官方 GSTLoRA 的跨域迁移实验

在同一张动漫输入图上测试：

1. `make the person laugh`
2. `make the hair curly`
3. `make the person sad`
4. `make the lines thicker`

统一设置：seed=0，28 steps，guidance scale=3.5，alpha=[1.0, 0.5, 0.0, -0.5, -1.0]。

主要观察：

- 卷发方向的连续变化最明显；
- 大笑和伤心存在一定迁移，但伴随局部姿态、表情或结构变化；
- `make the lines thicker` 没有形成清晰、稳定、单调的线宽变化；
- 官方 GSTLoRA 对常见人像属性具有一定跨风格迁移能力；
- 对新语义“线条加粗”的 zero-shot 泛化较弱。

## 4. 完成组会展示图

- 已整理四种 prompt × 五个 alpha 的 4×5 对比图。
- 行：laugh、curly、sad、thicker lines。
- 列：alpha=1.0、0.5、0.0、-0.5、-1.0。
- 该图用于展示 GSTLoRA 在动漫输入上的迁移能力及其局限。

## 5. 当前阶段结论

1. SliderEdit 的 PPS / STLoRA 训练链路已在 AMD ROCm 环境完整跑通。
2. 300 步训练已经产生可观察的连续控制效果。
3. 官方 GSTLoRA 并不能对所有新提示词稳定迁移。
4. “线条加粗”需要更明确的控制方向，后续可考虑专门训练单指令 GSTLoRA（目前从prompt控制实验看可能要否决），或用 lineart 提取与形态学膨胀构造明确监督信号。
