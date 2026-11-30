# Llama-3.2 配对实验：full FO / MeZO

**2026-11-30：扫描已完成，24 组配置、72 个 epoch checkpoint 全部评估完毕。** [最终结果](../results/llama_pair_sweep_20261129/README.md) · [交接说明](../docs/continuation.md) · [网格、验证和排队说明](../docs/llama_pair_sweep.md)。

下文的“首轮训练配置”记录最初 lr=1e-5 的基线；当前最佳超参数以最终扫描结果为准。

2026-11-29。两种作者发布的数学继续预训练 checkpoint，各比较 full FO 与 MeZO。循环版固定 4 loops；本轮没有 Hybrid 或 truncated。

| 模型 | 固定 revision | 参数量 | 结构 |
|---|---|---:|---|
| `smcleish/Recurrent-Llama-3.2-train-recurrence-4` | `c466903f9ab35d827438d6a3fffcca95c47a5c1e` | 1,385,228,288 | prelude 4 + 共享 core 6 × 4 + coda 4 |
| `smcleish/Llama-3.2-non-recurrent-posttrained` | `004e96ace360c1a37c08f4555227136e845087b3` | 1,498,482,688 | 普通 16 层 Llama，输入 embedding / 输出头不共享 |

文件清单、大小与发布哈希固定在 `sources.json`。循环版的模型/配置源码与已有 `vendor/raven` 逐字节一致；加载时再次核对。原版数据目录和 TinyLlama 实验保持独立。

## 数据与评估

复用 `/data_fs/zhangyuxuan/RavenMeZO/data/gsm8k` 的原始问题、完整解答、样本 ID、train/dev/test 分组及组内顺序。两个 Llama-3.2 tokenizer 文件逐字节相同，重新编码后共用同一份数据：6,961 train / 512 dev / 1,319 test。训练序列上限 1,024；若重新编码产生过长样本，准备程序报错而不静默改变划分。

Prompt 仍为 `Question: {question}\nAnswer: Let's think step by step.\n`。监督完整推理、计算标注、`####` 最终答案和 tokenizer EOS，prompt 不计算 loss。标签仅在数据阶段 shift 一次。训练时省略被 mask 位置的词表投影，但这些位置仍参与 attention 和完整反传；测试比较该实现与完整 logits 的 loss 和全部参数梯度。

生成评估使用全部 512 dev、greedy、state seed 98412、最长 1,024 新 token，EOS 或下一题标题停止；同一条生成轨迹分别评分前 256 token 和完整回答。沿用 `next_question_v1`，记录逐题输出、准确率、长度、停止原因和长预算纠正/损失的答案数。循环版保留随机 s0；正负扰动使用相同 s0。普通版无随机初态。

每组评估约第 1/2/3 epoch 的 checkpoint；full FO 流程另外评估发布模型作为该架构共用的初始基线。官方 test 留到选择完 dev 配置后再评估。TinyLlama 与 Llama-3.2 的 tokenizer 不同，二者 token CE 不直接横比；本配对内 tokenizer 相同。

## 首轮训练配置

- 两种架构的对应方法使用相同超参数、样本顺序：seed 42，全局 batch 16，microbatch 1，3 epochs / 1,306 steps。
- Full FO：FP32 AdamW，lr `1e-5`，betas `(0.9,0.999)`，epsilon `1e-8`，weight decay 0，clip 0；两卡 FSDP full sharding。FSDP 的梯度平均通过 world-size 缩放转换成全局答案 token 平均目标。
- MeZO：FP32 streaming SGD，lr `1e-5`，epsilon `1e-3`，每个全局 optimizer batch 一个 Gaussian 方向，ZO seed 12345；对全部参数做正负扰动，整个 batch 共享，先累计正扰动的所有 microbatch，再累计负扰动；无 norm matching、无裁剪、无 momentum。
- 两组均 3% warmup 后线性衰减，与现有 GSM8K 首轮设置一致；这是该协议下的首轮配对，不是原 MeZO 的 20K 恒定学习率实验。
- TF32 关闭，无量化；循环版只监督最后一轮输出，四轮均完整反传。
- CE 验证及 checkpoint：steps 436、872、1306。full FO 保存完整模型和每个 rank 的 optimizer shard；完成标记在所有文件写完后创建。

## 位置与后台执行

代码：`/data/zhangyuxuan/RavenMeZO/llama_pair`；环境复用 `/data/zhangyuxuan/RavenMeZO/.venv`。

所有模型、重新编码数据、checkpoint、日志和结果：

`/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129/`

下载后台会话：`llama-pair-download`。排队会话：`llama-pair-queue`。实验会话：`llama-pair-{recurrent,dense}-{full,mezo}`。

排队脚本每 180 秒检查一次，连续两次同时满足才认为 GPU 空闲：

1. `nvidia-smi` 没有该 GPU 的计算进程；
2. 已用显存不超过 256 MiB；
3. GPU 利用率不超过 5%；
4. 不属于本队列仍存活会话的预留 GPU。

启动前再检查一次。full FO 分配两卡，MeZO 分配一卡。模型下载校验、单元测试及两卡小模型梯度/恢复检查是全局门槛；每组先用实际模型的最长训练样本完成两步显存与数值验收，通过后才训练。任何验收失败都会停止该组，并留下 `status.json`、`run.log` 和 `exit_code`。

```bash
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
python -u -m llama_pair.queue
```

单组流程和恢复：

```bash
python -m llama_pair.run_job --family recurrent --mode full --gpus 0,1 \
  --storage /data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129
# 显式恢复同一组：追加 --resume，保持原 world size 和超参数。
# 训练已完成、仅恢复生成评估：追加 --resume --evaluate-only。
```

按作者论文 §4.3.2，这对数学继续预训练模型使用相同数据、顺序和约 50B tokens；循环结构带来的计算预算不同。本实验再使用相同 GSM8K SFT 协议进行比较。
