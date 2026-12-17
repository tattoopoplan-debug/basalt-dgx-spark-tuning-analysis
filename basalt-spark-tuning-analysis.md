# Basalt on DGX Spark：引擎升级与推理配方对比分析

日期：2026-12-17 ｜ 机器：NVIDIA DGX Spark（GB10，sm_121，128GB 统一内存，20 核 Arm）｜ 引擎：Basalt v0.8.0 ｜ 模型：Qwen4-35B-A3B NVFP4 pack（format v2，33GB）

## 1. 最终配方（本文结论）

| 项 | 值 | 说明 |
|---|---|---|
| 引擎 | Basalt v0.8.0（2026-12-15 发布） | 从 v0.7.1 升级，热态 +17% |
| KV 缓存 | `int8` | nvfp4 A/B 后否决，见 §3 |
| 草稿器 | `dflash2`，`spec=8` | 四种配方实测最优，见 §4 |
| 上下文 | `max-context=262144` | Hermes 实际每轮 ~120K |
| 其他 | `ple-io=ram`，`vision=dynamic`，`drafter=dflash2` | 沿用旧配方 |

实测速度：4-prompt harness（temp 0）冷跑 133.1 / 热跑 144.3 tok/s；120K 长上下文合成负载热态 ~194 tok/s；Hermes 真实流量 ~93-97 tok/s（差距原因见 §5）。

## 2. 升级：v0.7.1 → v0.8.0

部署方式：release tarball（sha256 对 release.json 校验）解到 `~/basalt-v0.8.0`，`uv sync --locked` 建 .venv（Python 3.15.3），配置文件复制过去，模型 pack 原地不动（配置用绝对路径）。systemd --user 单元改指新目录；旧版完整保留在 `~/basalt`，单元备份 `~/basalt/basalt-unit-v0.7.1.backup`。

兼容性：pack format v2 不变；驱动 580.196.07 ≥ 最低 580.95.05；`basalt doctor` + `config check` 通过；30s 加载完成。

4-prompt harness A/B（temp 0 流式，同一套提示词）：

| | v0.7.1 | v0.8.0 | 变化 |
|---|---|---|---|
| 冷跑均值 | 109.0 tok/s | 133.1 tok/s | +22% |
| 热跑均值 | 123.0 tok/s | 144.3 tok/s | +17% |
| 代码题（prompt4） | 141.4 tok/s | 169.7 / 174.6 tok/s | +21~23% |

提升来源（release notes 对照）：SM≤64 紧凑集成 GPU（明确点名 DGX Spark）的 NVFP4 专家解码 tile 改进、DFlash2 批处理优化、prompt-lookup 跳读窗口。

## 3. KV 缓存格式：int8 vs nvfp4

### 精度（官方数据，本 pack，对比 BF16 参考，410 会话 / 201,448 行 assistant）

| --kv | KLD mean | Top-1 一致率 | PPL ratio |
|---|---|---|---|
| int8 | 0.0714 | 93.66% | 1.0468 |
| nvfp4 | 0.0786 | 93.38% | 1.0544 |
| k8v5 | 0.0717 | 93.62% | 1.0475 |

nvfp4 对 int8 的代价：KLD +0.007、top-1 -0.28pp。本地实测佐证：temp 0 下两种配置的输出在第 30 个字符即分叉（贪心路径不同），但各自连贯合理；120K 上下文大海捞针（needle retrieval）两者都答对。

### 速度（本机实测，121K token 同一合成 prompt，4+4 样本）

| 场景 | int8 | nvfp4 | 差异 |
|---|---|---|---|
| 冷缓存 decode | 166.2 tok/s | 182.0 tok/s | +9.5% |
| 热稳态 decode | 193.8 tok/s | 191.7 tok/s | 持平（噪声内） |
| 冷 prefill TTFT | 17~21s | 17~21s | 持平 |

### 结论：维持 int8

官方 5090 上 nvfp4 长上下文 +9% 的收益在 Spark 上稳态消失——GB10 的 decode 瓶颈更多在专家流式读取（17.5GB 专家缓存走 RAM），KV 字节数占比小；精度代价却是实打实的。KV 体积 nvfp4 7.0KB/token vs int8 11.8KB/token，此消彼长在 GB10 上不成立。

## 4. 草稿模型配方探索

### 实测矩阵（~118K token 上下文，三类负载，decode tok/s）

| 配方 | prose | code | tool-JSON | 备注 |
|---|---|---|---|---|
| **dflash2 spec=8（现用）** | **102** | **119** | **130** | 全场景最优 |
| dflash2 spec=14 | 101 | 118 | 129 | 持平：块草稿单趟 7 token，窗口自适应 |
| mtp | 87 | 94 | 105 | -15~-21%；接受率高（60-78%）但窗口太小（dl<2.4） |
| dmtp | 83 | 92 | 122 | -6~-23%；hyper-connection 宽行起草在 GB10 不划算 |

### dmtp 在线附加方法（供复测）

发布 pack 无 dmtp 节，但可以用仓库工具在线附加（不重转换、不动其他节、bit-for-bit 可回退）：

1. 下载草稿：HF `Piggy12/Qwen4-35B-A3B-dmtp`（718MB BF16，config architectures=DFlash2DraftModel）
2. 从 GitHub 拉 `tools/convert/dmtp_attach.py` + `dfly_attach.py`（release 归档不带 tools/convert）
3. 直接调函数：`add_dmtp(Namespace(dmtp=草稿目录, into=pack路径, undo_dir=撤销目录))`，PYTHONPATH 指到 `tools/` + 脚本目录
4. 坑：undo_dir 必须尚不存在（append_section 自己创建）
5. 结果：pack 增加 dmtp 节（+718MB，21 节），引擎不用该节时零影响；undo 文件保留在 `~/.hermes/cache/scratch/dmtp-undo`

### 结论：维持 dflash2 + spec=8

草稿侧已到顶。Hermes 体感速度的剩余瓶颈是上下文规模与真实流量接受率（§5），不是草稿配方。

## 5. Hermes 真实流量为什么比跑分慢一半

Basalt `/metrics` 实录（Hermes 每轮请求）：prompt 118-120K tokens，decode 93-97 tok/s，草稿接受率 45-53%；对比合成短 prompt 跑分 130-175 tok/s、接受率 64-84%。

三个差距来源：

1. **上下文规模（主因）**：每轮携带 ~120K token（系统提示 + 工具定义 + 技能 + 记忆 + 全部历史）。decode 每 token 需读全部 KV 历史，速度从短上下文的 130-175 掉到 93-97。
2. **接受率**：agent 流量（长上下文 + 推理 + 代码/JSON）的 DFlash2 接受率 45-53%，远低于跑分的散文流量，投机解码收益缩水。
3. **偶发 17s TTFT**：引擎重启后首轮前缀缓存全空，120K token 现场 prefill（~6.9K tok/s）。命中缓存时 TTFT 仅 0.1s 级。

有效杠杆排序：压上下文（会话压缩 / 精简技能加载）＞ 接受率（随任务类型，不可直接调）＞ KV 格式（已证无效）。

## 6. 回退点备忘

| 对象 | 回退方法 |
|---|---|
| 引擎版本 | 恢复 `~/basalt/basalt-unit-v0.7.1.backup` → `daemon-reload && restart basalt`（旧版二进制/venv 完整保留） |
| KV 格式 | 配置 `kv` 字段改回 `int8`（当前即 int8） |
| dmtp 节 | pack undo 文件 `~/.hermes/cache/scratch/dmtp-undo`（注意 scratch 24h 清理策略，长期保留需转移） |
| vLLM 备选 | `docker start qwen4-35b-vllm`（:8888，~65 tok/s，10 天前停止） |

测试脚本随仓库保存：`tools/kv_ab.py`（KV A/B）、`tools/drafter_ab.py`（草稿矩阵）。
