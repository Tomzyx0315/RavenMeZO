# 现有 Llama 上的 MeZO 原文任务

目标是检验：把任务换成 MeZO 原文的 SST-2 和 SQuAD，现有 Llama 配对模型上的 MeZO 能否获得明显收益。两个模型均从发布权重开始，普通版约 1.50B，循环版约 1.39B、固定 4 loops；保留 FP32、关闭 TF32。代码位于 `llama_pair/mezo_tasks/`，独立于 APIGen 和 HybridOp。

协议参考 [官方 large_models 实现](https://github.com/princeton-nlp/MeZO/tree/552cb1b710767f9a6e1dc8f9645d7640376f9941/large_models)。沿用其任务、prompt、训练预算和主要超参，模型及计算精度使用当前配对设置；首轮单 seed。

## 数据与目标

| 任务 | Train / dev / test | 训练与评估 |
|---|---|---|
| SST-2 | 1,000 / 500 / 872 | `句子 It was` 后比较 ` terrible` 与 ` great`；两个候选平均 token log-prob 上的分类 CE，评估 accuracy |
| SQuAD 1.1 | 1,000 / 500 / 1,000 | `Title / Context / Question / Answer`；仅答案和末尾换行计算 token CE，greedy 生成后评估 F1 / EM |

使用官方 `RandomState(0)` 抽样：train/dev 从官方 train 无重叠抽取，test 从官方 validation 抽取；SST-2 validation 只有 872 条，全部使用。两个模型共用完全相同的样本及编码。最长输入分别为 61 和 773 tokens，没有截断样本。SQuAD 最多生成 50 tokens，EOS 或换行停止；训练用第一条参考答案，评分取所有参考答案中的最高分。

数据固定版本：SST-2 `nyu-mll/glue` 的 `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`；SQuAD `rajpurkar/squad` 的 `7b6d24c440a36b6815f21b70d25016731768db1f`。具体样本索引、数据及代码 hash 见固定 `plan.json`。

## 训练配置

| 设置 | Full FO | MeZO |
|---|---|---|
| 优化器 | Adam，β=(0.9, 0.999)，eps=1e-8 | 无动量 SGD |
| 预算 | 5 epochs，625 steps | 20,000 steps |
| 全局 batch | 8 | 16，保留 epoch 末尾的 8 条 partial batch |
| 学习率 | 1e-6、3e-6、1e-5、5e-5、8e-5 | SST-2：1e-7、1e-6；SQuAD 另加 5e-7 |
| 日程 | 线性衰减，无 warmup | 恒定，无 warmup |
| Weight decay / clipping | 0 / norm 1 | 0 / 关闭 |
| ZO | — | ε=1e-3，全参数，每个全局 batch 一个 Gaussian 方向 |
| 验证与保存 | 每 125 steps | 每 4,000 steps |
| GPU | 2 卡 FSDP，逐 block 重算 | 1 卡，无 backward |

训练 seed 42，随机初态 seed 23817，ZO seed 12345；正负探测使用相同初态，SST-2 两候选的公共前缀也共用初态。SQuAD 的 CE 按全局监督 token 数汇总，SST-2 按样本数汇总。epoch 内使用固定 Python 随机打乱，不要求与旧版 Trainer 逐步数据顺序一致。

每组按最低 dev CE 选 trained checkpoint；比较学习率时看该 checkpoint 的 dev 任务指标。test 仅报告，不参与选取。每组保存 best 和 latest checkpoint；暂停后显式恢复，保留优化器与数据步数。FO 和 MeZO 使用原文各自的预算，并非等步数或等 FLOPs 比较。

## 运行状态与入口

12 月 3 日已补上较小 FO 学习率并恢复等待队列；普通版 FO 1e-5 的 500 步文件通过完整性检查。保存阶段改为 Gloo CPU 同步，正式恢复前增加双卡保存/重载校验。第二版配置见 `results/mezo_tasks_20261202/plan_revision2.json`，[恢复记录](../results/mezo_tasks_20261202/recovery_20261203/README.md) 保存代码版本、测试和启动状态。下文首次启动状态为历史记录。

2026-12-02 22:24，数据准备完成，21 项新 CPU 检查与 6 项既有模型检查通过。hd-4 的 8 张卡均有计算进程，队列已启动，尚未占卡；GPU 校验和实际显存检查仍待执行。

12 月 3 日扩展后队列共 36 项：2 项双卡校验、4 项原始模型基线（各自先测真实模型显存）、30 组训练。原有配置和结果复用，新增 FO 1e-6 / 3e-6 优先。顺序为双卡校验 → SST-2 两模型基线 → SST-2 扫描 → SQuAD 两模型基线 → SQuAD 扫描。任何校验或任务失败都会停止派发。

- 代码和环境：`/data/zhangyuxuan/RavenMeZO`。
- 数据、模型以外的本轮大文件及结果：`/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_tasks_20261202`。
- 模型复用：`/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129/models`。
- 启动：`bash scripts/hd4_mezo_tasks.sh`；tmux 会话 `mezo-tasks-queue`。
- 状态：study 下 `setup/queue_status.json`；每组日志 `runs/<job>/run.log`，训练指标 `train/metrics.jsonl`。

每 180 秒检查一次 GPU；连续两次同时满足无计算进程、显存 ≤256 MiB、利用率 ≤5%，且未被本队列预留，才可分配；启动前再次检查。普通版 FO 两卡、MeZO 一卡，显存比较需注明卡数。初始配置和测试记录同步到本地 `results/mezo_tasks_20261202/`。
