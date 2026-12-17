# basalt-dgx-spark-tuning-analysis

Basalt 推理引擎在 DGX Spark（GB10）上运行 Qwen4-35B-A3B 的配方调优记录：v0.7.1→v0.8.0 升级 A/B、KV 缓存 int8 vs nvfp4 对比（精度+速度）、草稿器配方探索（dflash2/mtp/dmtp/spec），以及 Hermes agent 真实流量与跑分速度差异的归因分析。

## 文档

- [完整分析（Markdown）](basalt-spark-tuning-analysis.md)
- Wiki 页：[Home](https://github.com/tattoopoplan-debug/basalt-dgx-spark-tuning-analysis/wiki)

## 结论速览

| 调优项 | 结论 |
|---|---|
| 引擎升级 | v0.8.0 热态 +17%（123.0 → 144.3 tok/s），冷跑 +22% |
| KV 格式 | 维持 int8：nvfp4 稳态无收益、精度有代价 |
| 草稿器 | 维持 dflash2 + spec=8：四种配方矩阵全场景最优 |
| Hermes 速度差 | 主因是 ~120K 上下文规模与 45-53% 草稿接受率，非引擎故障 |

## 测试脚本

- `tools/kv_ab.py` — KV int8 vs nvfp4 长上下文 A/B（121K token 合成 prompt + needle 检索 + 贪心一致性）
- `tools/drafter_ab.py` — 草稿配方矩阵（prose/code/tool-JSON × 118K 上下文，读引擎 /metrics 的 decode_tok_s 与接受率）

环境：Basalt v0.8.0（`~/basalt-v0.8.0`），模型 pack `~/basalt/models/Qwen4-35B-A3B-NVFP4.basalt`（已含附加的 dmtp 节，+718MB，可回退）。
