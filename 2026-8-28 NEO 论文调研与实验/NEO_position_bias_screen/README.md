# NEO 多图位置偏差简化实验

本目录实现固定种子 `20260824` 的 8 个基础模板、32 个正式样本。每个样本由两张独立的 512×512 PNG 构成；黑框中的符号按 `S_A`、`S_X`、`D_A`、`D_X` 四种条件比较。

## 复现

复核当前已提交数据（与 manifest 中的哈希对应）需要 Node.js：

```bash
node src/generate_dataset_fallback.mjs
python src/analyze.py
```

`src/generate_dataset_fallback.mjs` 是本仓库数据的实际生成器。`run.sh` 默认复核数据;传入 `server` 参数才调用待验证的服务器推理脚本。

`run_eval_server.py` 需要已审阅的本地模型目录及 `--model-dir` 参数,且尚未端到端验证。当前仓库没有模型预测结果。

## 文件说明

- `data/manifest.jsonl`：32 条样本的答案、坐标、位移、路径与 SHA-256。
- `artifacts/contact_sheet.png`：8×4 条件的双图预览。
- `src/analyze.py`：在产生原始预测后计算四格准确率和一致性差距。

提示词固定为：`Compare only the two symbols inside the black boxes. Are they the same symbol design? Answer only A or B. A = same. B = different.`
