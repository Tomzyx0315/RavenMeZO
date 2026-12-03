# RavenMeZO

在 GSM8K 上研究循环模型的 FO / ZO 微调。当前已完成 Llama-3.2 普通版与固定 4 loops 循环版的学习率/优化器配对扫描，以及循环次数与 GGN 有效秩的诊断。

- **新 session 入口：[交接说明](docs/continuation.md)。** 包含当前结论、服务器文件位置和待研究问题。
- 当前结果：[MeZO 原文任务的最新汇总](results/mezo_tasks_20261202/update_20261203_1919.md)，SST-2 扫描全完成，SQuAD 继续运行；[实验协议](docs/mezo_tasks.md)。
- APIGen 结果：[FO / MeZO 扫描、长训与几何诊断](results/apigen_update_20261202/README.md)。
- 最新训练结果：[24 组配对配置的最终结果](results/llama_pair_sweep_20261129/README.md)。
- 最新几何结果：[精确 JVP 测量与样本敏感性](results/hd4_loop_geometry_exact_20261129/README.md)。
- Llama 配对的模型与使用方式：[llama_pair/README.md](llama_pair/README.md)。

以下保留原始 Raven-TinyLlama 四组实验的架构、梯度路径与起始配置。其 [2026-11-25 逐步训练记录](results/hd1_20261125/formal/README.md) 的早期生成评分后来修正；当前应参考 [评分修正](results/hd4_20261129/README.md) 和 [512 条 dev 的 SFT 基线](results/hd4_sft_baseline_20261129/README.md)。

模型：`smcleish/Recurrent-TinyLlama-3T-train-recurrence-4`，固定 revision
`80ae03166c4a3783ae74c8c17226974790a1dd19`。复用发布 checkpoint 的模型代码和权重布局。
实际独立参数 844,171,264；其中共享 core + adapter 为 360,742,912。

```text
4 层 prelude → [adapter + 8 层 shared core] × 4 → 4 层 coda → LM head
      └──────────── 每一轮直接注入 e ─────────────┘
```

令 `e = P(x)`，`s_t = F_theta(W_s s_{t-1} + W_e e)`，`L = CE(C(s_4), answer)`。
`theta` 在本文包含 adapter 和 core。每次训练抽样随机 `s_0`，四组按 step/example ID
配对同一份随机状态。只监督最终 `s_4`；不添加中间辅助 loss。

## 四组方法

| 模式 | 共享参数的梯度 | Prelude / coda |
|---|---|---|
| `mezo` | 全模型 loss 的两点 Gaussian ZO | 同样用 ZO；没有 backward |
| `truncated` | 只保留第 4 轮 FO，前三轮无图 | Prelude 保留末轮直接注入的 FO；coda 完整 FO |
| `full` | 四轮完整 BPTT | 完整 FO |
| `hybrid` | 前三轮局部 ZO + 第 4 轮 FO | 与 truncated 相同；不补早期 prelude 路径 |

MeZO 和 Hybrid 均为 **每个全局 optimizer batch 一个方向**，所有 rank/microbatch
共享同一方向。正负探测使用相同数据和 `s_0`，优化器每个全局 batch 只更新一次。
方向通过 seed 重建；此处默认 SGD 的纯 MeZO 不建立 `.grad` 或 Adam 状态。Llama 配对中的 MeZO-AdamW / momentum 另有持久优化器状态。

Hybrid 在未扰动模型上算出 `v = dL/ds_3`，用

```text
Phi(theta) = <stopgrad(v), s_3(theta; stopgrad(e), s_0)>
c = [Phi(theta + epsilon*z) - Phi(theta - epsilon*z)] / (2*epsilon)
g_shared = g_last + lambda * c*z
```

这里一对探测会重跑整个前三轮，联合估计三轮贡献之和；不是每轮单独抽方向。
先完成末轮 FO backward，再修改权重做探测，避免破坏 backward 保存的参数版本。
实际计算先相减 `s_3^+ - s_3^-` 再与 `v` 内积，减轻标量差分消减。
这与纯 MeZO 的端到端 loss 探测是两个明确区分的实验臂。

默认 `lambda=1`，不做 norm matching。可选 `--norm-ratio 0.1`，在全局梯度汇总后
将 ZO 范数调为末轮共享 FO 的 0.1 倍，再乘 lambda。不会对每个 microbatch 分别归一化。

## 数据与起始超参数

GSM8K `main`：从官方 train 固定留出 512 条作为 dev，官方 test 只做最终评估。
训练目标包含完整推理过程及 `####` 数字答案，prompt token 不计算 loss。
prepare 会记录数据 revision、tokenizer revision、划分种子和样本数。
已准备的划分为 6,961 train / 512 dev / 1,319 test，没有超长样本。

| 配置 | 起始值 |
|---|---|
| Loop 数 / 有监督输出 | 固定 4 / 仅第 4 轮 |
| 输入长度 | 1024 tokens |
| 全局 batch / 每卡 microbatch | 16 / 1 |
| 训练长度 | 3 epochs |
| 优化器 | 四组统一 SGD，无 momentum |
| 学习率 | `1e-5`，3% warmup 后线性衰减 |
| Weight decay / clipping | 0 / 关闭 |
| ZO epsilon / lambda | `1e-3` / 1 |
| 参数和计算精度 | FP32；关闭 TF32 |
| 数据 / 状态 / ZO seed | 42 / 23817 / 12345 |
| 验证 | 每 200 步，全部 dev 的 CE + 固定 64 条的 greedy accuracy |
| 生成长度 | 最多 256 个新 token |
| 保存 | 每 200 步及退出时；默认只保留最近 2 个 checkpoint |

这些是最初四组统一 SGD 的历史设置。随后已完成 TinyLlama 的 full-FO AdamW 学习率扫描，以及独立 Llama-3.2 配对模型的 FO / MeZO 学习率和优化器扫描；TinyLlama 四组尚未分别完整调参。当前评估采用全部 512 dev、最长 1,024 新 tokens 和 `next_question_v1` 评分，见上方结果链接。

超长训练样本整条丢弃并记录，避免训练时裁掉最终答案。Dev/test 的问题全部保留用于生成；
它们的 CE 视图可能截断，会在 manifest 中记录。测试结果要同时报告生成长度及答案提取规则。

## 使用

Python 3.10+。CPU 验证使用 Python 3.12、PyTorch 2.6.0、Transformers 4.51.0。
服务器上可先选用已有 CUDA PyTorch 环境，再安装其余依赖。

```bash
python -m pip install -e '.[test]'
python -m raven_mezo.data --output data/gsm8k
python -m pytest -q
```

服务器上的模型、数据、结果和下载缓存放共享大盘，例如：

```bash
export HF_HOME=/data_fs/zhangyuxuan/RavenMeZO/hf_cache
export DATA_DIR=/data_fs/zhangyuxuan/RavenMeZO/data/gsm8k
export RUN_ROOT=/data_fs/zhangyuxuan/RavenMeZO/runs
python -m raven_mezo.data --output "$DATA_DIR"
```

网络需要镜像时可设置 `HF_ENDPOINT`。模型权重只在首次调用训练/评估/诊断时下载；
也可以通过 `--model-dir /path/to/checkpoint` 使用完整的本地官方 snapshot。

四个独立入口，默认单卡；设 `NPROC=8` 可在已分配的八张 GPU 上运行：

```bash
NPROC=8 bash scripts/mezo.sh
NPROC=8 bash scripts/truncated.sh
NPROC=8 bash scripts/full.sh
NPROC=8 bash scripts/hybrid.sh
```

`scripts/compare.sh` 依次执行四组，不自动寻找空闲 GPU。可以用 `CUDA_VISIBLE_DEVICES`
指定已分配的 GPU。全局 batch 必须整除 `NPROC * MICRO_BATCH`。

```bash
# 单独的 norm0.1 变体；使用新目录保存，避免混入原始 Hybrid。
bash scripts/hybrid.sh --norm-ratio 0.1 --output runs/hybrid_norm01_seed42

# 续训保留原来的总步数和学习率日程。
bash scripts/full.sh --resume runs/gsm8k_full_seed42/step_000200.pt

# 最终在全部官方 test 上生成并保存逐题答案。
python -m raven_mezo.evaluate --checkpoint runs/gsm8k_full_seed42/step_001306.pt \
  --data-dir data/gsm8k --split test --output runs/full_test.json

# 精确测量前三轮与末轮梯度，以及各轮状态变化。
python -m raven_mezo.diagnose --data-dir data/gsm8k --samples 4 --output runs/initial_diagnostic.json
```

上面的 checkpoint 步数仅为示例，以实际 `latest.txt` 为准。SIGINT/SIGTERM 会在完成当前
optimizer step 后保存；SIGKILL 无法保存。`--keep-checkpoints` 可调整保留数量。

训练日志为 `metrics.jsonl`。纯 MeZO 的训练 `loss` 是正负探测 loss 均值，
`loss_kind=probe_mean`；比较四组 loss 时应使用统一的 **dev CE**。
另外记录方向导数、梯度范数、每步时间和峰值显存。四组更新步数相同不代表 FLOPs 相同。

## 随机初态、随机深度与 truncated

原模型使用随机初态、随机训练深度；每次只在采样到的最终深度计算一次 loss，
并非一次前向中对所有中间状态同时监督。本实验把微调深度固定为 4。

这些训练机制可能鼓励不同深度/初态得到稳定输出。但 `s_t ≈ s_(t-1)` 本身不能证明
省略早期参数梯度无害。在局部近似 `J = dF/ds`、`B = dF/dtheta` 相近时：

```text
g_full ≈ B^T [I + J^T + (J^T)^2 + (J^T)^3] v4
g_truncated ≈ B^T v4
```

需要测量 Jacobian 连乘对当前 loss 梯度的影响。`diagnose` 输出早三轮和末轮梯度范数、
夹角、完整梯度分解误差、每轮状态变化和边界 VJP 范数。它是离线精确 FO 诊断，不在日常
ZO 训练中执行。

原 Raven 的标量 `num_steps=4` 是无梯度推理路径。我们的 full 和 truncated 路径分别
与原实现 `(0,4)`、`(3,1)` 的输出和梯度对照验证，避免把推理接口误用成 FO 训练。

模型来源、授权和核查链接见 [THIRD_PARTY.md](THIRD_PARTY.md)，测试记录见
[docs/validation.md](docs/validation.md)。

hd-1 的环境复用、存储目录、tmux 队列和 GPU 空闲判定见 [docs/hd1.md](docs/hd1.md)。

## Llama-3.2 配对实验

普通 16 层 Llama 与固定 4 loops 的循环 Llama，各运行 full FO / MeZO。独立实现、固定模型版本、数据与评估协议及后台队列说明见 [llama_pair/README.md](llama_pair/README.md)。
