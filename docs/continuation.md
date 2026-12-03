# RavenMeZO 交接说明

更新于 2026-12-03。当前任务是 **用现有 Llama 配对模型跑 MeZO 原文的 SST-2 和 SQuAD**。APIGen 与 GSM8K 的结果保留在下文。

## 从这里接续

12 月 3 日 19:19：SST-2 的 14 组训练与评分全完成，中断的普通版 FO 已成功补完。按 dev accuracy 选 LR，两模型 FO 都是 3e-6、MeZO 都是 1e-6；test accuracy 普通版 FO/MeZO 为 87.96%/82.34%，循环版为 86.70%/82.68%。SQuAD 已完成小 LR FO 和普通版两组 MeZO：普通版 FO 3e-6 为 77.85 F1 / 67.50 EM，MeZO 5e-7 为 71.67 / 60.90；循环版 FO 3e-6 为 77.46 / 68.10，循环版 MeZO 仍在训练。总计 20/30 组训练完成、5 组进行中、5 组待派发，队列正常且没有新失败。使用 `plan_revision2.json`，FO 网格 1e-6/3e-6/1e-5/5e-5/8e-5，保存阶段采用 Gloo CPU 同步。详情见 [最新完整结果](../results/mezo_tasks_20261202/update_20261203_1919.md)；[恢复记录](../results/mezo_tasks_20261202/recovery_20261203/README.md) 保留旧代码/计划和验证信息。此次只读状态并归档，没有改变训练配置。下文为较早的历史状态。

12 月 3 日 09:43 最新状态：SST-2 普通版 MeZO 1e-6 的选中 8k checkpoint 达到 dev/test 82.80%/82.34%；循环版 MeZO 1e-7 完成 20k，达 79.80%/81.54%。循环版 FO 1e-5 完成，选中 125 步为 65.80%/63.53%；普通版 FO 在 500 步保存阶段 NCCL 超时，rank 0 写约 6 GB 优化器状态超过 10 分钟，队列因此于 05:29 停止派发。500 步与 best 125 步文件保留，恢复前需验证。循环版 MeZO 1e-6 仍在 GPU 4 训练（16,184/20,000），其他七卡空闲；其余 FO 与 SQuAD 未启动。此次仅汇总，没有重启或改配置。APIGen 最后生成评估全完成，循环长训 12k/16k/20k 都是 0。详见 [最新结果及异常](../results/mezo_tasks_20261202/update_20261203_0943.md)。

12 月 2 日 22:24，用户明确选择“我们的模型、他们的 task”，沿用普通版约 1.50B Llama 和固定 4 loops 循环版约 1.39B，从发布权重开始。SST-2 / SQuAD 数据已准备；27 项 CPU 检查通过。新代码在 `llama_pair/mezo_tasks/`，固定配置和队列状态在 `results/mezo_tasks_20261202/`，完整协议见 [MeZO 原文任务](mezo_tasks.md)。hd-4 的 `mezo-tasks-queue` 已启动，8 张 GPU 均被其他任务占用，尚未启动 GPU 校验和训练；每 180 秒检查，连续两次空闲后派发。队列先双卡校验，再 SST-2 基线与扫描，再 SQuAD 基线与扫描；每个模型的基线前先实测 FO / MeZO 显存。共 22 组训练，FO Adam 5 epochs，MeZO SGD 20k steps、epsilon=1e-3，保留 FP32 和 TF32 关闭。study 位于 `/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_tasks_20261202`。以下时间较早的状态为历史记录。

最新检查为 **12 月 2 日 10:06**：APIGen 首轮 16 组扫描及 8 组几何诊断全部完成；两组 MeZO 长训都跑满 20,000 步，普通版生成评完，循环版在评第 12,000 步 checkpoint。FO 网格内最佳 LR=3e-5，普通/循环准确率为 81.84%/80.86%。小扰动长训两组后期均失稳：普通版最低 CE 0.8599（10k），已评生成最好 7.23%（12k），最终 CE 8.8960；循环版最低 CE 1.3187（5k），最终 8.7824。点态 GGN 秩约 11–28，首轮 MeZO checkpoint 的曲率代价 Q 约 148/175；epsilon=1e-4 的方向导数误差为 0.18%–0.56%。完整表格、单步下降量和固定样本限制见 [最新汇总](../results/apigen_update_20261202/README.md)，同目录保存指标摘要快照。GPU 4 运行循环版生成评估，其余七张卡空闲；此次未修改服务器任务。下文更早的排队状态为历史记录。

12 月 2 日 11:23，用户已明确授权原始训练/诊断日志跨主机归档并 commit+push。归档位于 `results/apigen_update_20261202/raw_logs_20261202_1123.tar.gz`，含 18 份训练逐步指标和 8 份诊断原始记录，另有文件 SHA-256 清单；提交前 69 项 CPU 检查通过。11:24 快照显示循环版仍在评估 12k checkpoint。

实际仓库是 `/Users/tomzyx0315/Desktop/github2/RavenMeZO`，GitHub 为 [Tomzyx0315/RavenMeZO](https://github.com/Tomzyx0315/RavenMeZO)，分支 `codex/raven-mezo`。当前聊天的工作目录仍可能是相邻的 `HybridOp`；那是此前 FineWeb-Edu 从头预训练项目，不要混用代码、模型和结果。

当前任务见 [APIGen 基线协议](apigen.md)：原版 Salesforce APIGen-60k 已完成授权下载、划分和两个原始模型的评估。排除 260 条工具名重复记录后，train/dev/test = 58,204/512/1,024，无超长丢弃；15 项 CPU 检查通过。512 条 dev 的严格完整调用匹配两组均为 0；提取 JSON 后普通版为 4/512（0.78%）、固定 4 loops 循环版为 0/512。提取后的调用格式合规率分别为 26/512 和 0/512，主要可见问题是输出协议和指令遵循。这是微调前的基线；test 未使用。结果与完整运行快照见 [APIGen 基线](../results/apigen_baseline_20261130/README.md)。

用户于 12 月 1 日授权 APIGen 微调：FO 用 Adam、MeZO 用无动量 SGD，并选择先扫 1 epoch。已准备 16 组配对学习率，完整配置见 [APIGen 扫描](apigen_sweep.md) 及 `results/apigen_sweep_20261201/plan.json`；32 项 CPU 检查、双卡梯度与恢复检查、真实模型最长样本显存检查均通过。服务器队列在 `apigen-sweep-queue` tmux 会话，00:21–00:22 首批 5 组已启动（FO 3e-6 两模型、MeZO 1e-6 两模型、循环版 FO 1e-5），剩余 11 组自动排队。启动记录及验证摘要见 [本轮运行记录](../results/apigen_sweep_20261201/README.md)。新 study 为 `/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_sweep_20261201`。

12 月 1 日 10:11 的 APIGen 快照：9 组完整完成、4 组在训、3 组排队。循环版 FO 1e-5 为 79.69%，FO 3e-6 普通/循环为 69.73%/68.36%；已完成 MeZO 最好为循环版 1e-6 的 1.95%。循环版 MeZO 1e-5 从约 200 步开始失稳，最近训练 probe loss 约 13.4（仍有限，未修改或停止队列）。详见 [中期更新](../results/apigen_sweep_20261201/update_20261201_1011.md)，其中保存了逐步 loss/梯度压缩日志。

12 月 1 日 MeZO 实现核验已完成：直接执行官方四个 ZO 方法，在真实模型、同一 16 条 batch 上，普通/循环版更新向量相对差异为 0.00145% / 0.00070%。固定两条短样本、每模型三个方向，epsilon=1e-3 的方向导数误差为 7.36%–34.73%，降至 1e-4 后为 0.20%–0.49%；这是差分偏差，不是完整 ZO 梯度方差。全部诊断在 CPU 上完成，训练代码/队列未改。详见 [MeZO 核验](../results/mezo_audit_20261201/README.md)。10:41 的完整 [验证 CE 汇总](../results/mezo_audit_20261201/ce_summary.md) 中，循环版 MeZO 1e-5 半程 CE 已升到 10.7401。后续先核验 epsilon 的训练影响；当前 3,638 步线性衰减也不同于原文 OPT MeZO 的 20,000 步恒定学习率。

用户已确认从原始权重重新开始 MeZO 长训：普通/循环各一组，SGD、恒定 LR=3e-6（按最低 dev CE 选择）、epsilon=1e-4、20,000 步、无 warmup。每 1,000 步测 dev CE，保存 3,638/8,000/12,000/16,000/20,000 步，训练后依次完整评估生成。新 tmux 队列为 `apigen-mezo-long-queue`，等待原扫描全部任务派发后，再按原空闲规则取卡；每组一张卡。5 项 CPU 检查通过，原训练代码保持其固定 hash。配置、启动快照及有效维度讨论见 [长训记录](../results/apigen_mezo_long_20261201/README.md)。APIGen 有效维度测量已另排队（见下段），尚无结果；不能把旧 GSM8K 点态 GGN 秩直接用于当前任务。

APIGen 几何诊断已获授权并排队，tmux 为 `apigen-geometry-queue`：普通/循环各测原始、FO 3e-6 第 3,638 步、MeZO 3e-6 第 3,638 步、以及长训 MeZO 第 20,000 步，共八组。固定 32 train + 32 dev，测全参数点态 GGN 有效秩、梯度方向曲率、FO-SGD/理想单方向 ZO/两档 epsilon MeZO 的独立单步 train/dev loss 变化。8 项 CPU 检查通过；每种模型的真实 GPU 预检排在正式测量之前，尚无测量结果。等待原扫描和长训全部派发，再取空闲卡，最多同时两组；长训 checkpoint 完成后自动追加。详细协议、代码和固定计划见 [APIGen 几何诊断](../results/apigen_geometry_20261201/README.md)。

此前结果：

- [Llama 配对最终结果](../results/llama_pair_sweep_20261129/README.md)：24 组配置、72 个 epoch checkpoint 的评估全部完成。
- [配对模型与数据协议](../llama_pair/README.md)：模型版本、架构、训练和生成评估设置。
- [精确曲率结果](../results/hd4_loop_geometry_exact_20261129/README.md)：最终有效秩、异常样本及测量解释。

APIGen 普通版于 11 月 30 日 23:03、循环版于 23:36（北京时间）评完，全部进程退出码为 0。23:57 检查时 hd-4 的 8 张 GPU 均空闲；新任务启动前重新检查。

## 已经得到的结论

**Llama 配对。** 两个作者发布的模型都经过约 50B tokens 的数学继续预训练，数据和 token 数配对，计算量不相同。普通版约 1.50B；循环版约 1.39B，结构为 prelude 4 层 + 共享 core 6 层 × 4 + coda 4 层，含 adapter，每轮直接注入 prelude 输出，随机初态 s0。微调仅监督最终输出，没有中间辅助 loss。此配对仅比较 full FO / MeZO，没有 truncated / Hybrid。

全量 512 dev、单 seed 42，选择网格内最佳学习率和 epoch：普通版初始 38.28%，最佳 MeZO 39.06%，FO 48.63%；循环版初始 42.58%，最佳 MeZO 45.51%，FO 54.69%。MeZO 在当前预算下明显弱于 FO。循环版 MeZO-AdamW 的最好学习率仍在网格上边界，不能据此确定全局最优优化器。

**优化协议。** 6,961 train / 512 dev / 1,319 test；官方 test 尚未使用。3 epochs、1,306 steps、global batch 16、microbatch 1，FP32、TF32 关闭，3% warmup 后线性衰减，weight decay 和 clipping 均为 0。MeZO 是每个全局 batch 一个 Gaussian 方向、两点差分 epsilon=1e-3、全参数更新，无 norm matching；换 SGD / momentum / AdamW 不改变梯度估计器。完整扫描网格见 [扫描协议](llama_pair_sweep.md)。

**评估。** 比较 dev 生成准确率，不能仅按 CE 排序：CE 更低曾对应更差的答题准确率。生成最长 1,024 tokens，greedy，EOS 或下一题标题停止；256-token 分数取同一次生成的前缀。评分规则为 `next_question_v1`，旧版“取整段最后一个数字”会被模型续写下一题污染。不要拿早期 64 条旧评分与当前 512 条结果直接比较。

**曲率。** 同一个发布 checkpoint、固定 32 条训练样本，在 1/2/4/8/16 loops 下，全参数点态 GGN 秩分别为 61.40/58.42/28.72/3.05/2.37。8/16 loops 的极低值主要依赖一条样本；配对去掉它后，4/8/16 loops 为 41.67/19.54/24.37，不再单调。以精确 forward AD JVP + reverse AD VJP 结果为准，旧有限差分谱估计受步长影响。`tr(G)/lambda_max(G)` 不是 MeZO 定理中的邻域 Hessian 上界有效秩；95% 区间仅刻画固定样本下 trace 探测的 Monte Carlo 误差。

早期 TinyLlama 的同点诊断中，相对梯度误差约 1.8 万，但 88/96 个一次性 ZO 更新能降低同一个 batch 的 loss；这不能保证跨 batch 或生成指标改善。各训练轨迹上的梯度范数之比，也不是同点相对估计误差。详见 [TinyLlama 曲率与评分修正](../results/hd4_20261129/README.md) 和 [完整 SFT 基线](../results/hd4_sft_baseline_20261129/README.md)。

## 最近讨论与下一步候选

用户最近问：高曲率样本有什么特殊性，以及 MeZO 的后续工作有哪些。

- 样本为诊断 index 21（零起始）、数据 ID 4653，罐头数量的一元一次方程题，答案 100 正确。155 tokens / 85 个监督 tokens，并不突出地长。已确认的是高循环数时参数敏感性集中；具体 token、层、初始状态依赖还没有定位，不能把代数格式或答案标注当作已证实原因。原文与贡献占比在曲率结果页。
- 值得优先研究 [Sparse MeZO](https://arxiv.org/html/2402.15751)（选择较小幅值的部分权重扰动）和 [LOZO](https://arxiv.org/html/2410.07698) / [LOZO+](https://proceedings.mlr.press/v306/fang26k.html)（低秩子空间，后者用 loss 反馈筛选方向）。低维搜索是否有用取决于保留多少有效信号，不能等同于准确估计全参数梯度。
- 其他相关路线：[MeZO-SVRG](https://proceedings.mlr.press/v235/gautam24a.html) 用参考估计减少波动；[DiZO](https://arxiv.org/html/2502.03304) 学习层间位移尺度；[AdaMeZO](https://proceedings.mlr.press/v306/cai26a.html) 减少 Adam 式状态存储，不等同于已测的普通 MeZO+AdamW。

这些目前都是讨论候选，没有决定实现或启动。若继续做实验，优先明确要检验的是样本/随机初态敏感性、降低搜索维数，还是增加 ZO 训练预算；保持相应对照和可比较的计算预算。

## 文件与代码入口

主要实验机是 `hd-4`。本地 SSH 配置中 hd-1/bj1 的别名是 `hd`。使用已有 SSH 配置和认证，不把口令写进仓库。

| 用途 | 服务器位置 |
|---|---|
| 代码 / 环境 | `/data/zhangyuxuan/RavenMeZO` / `.venv` |
| Llama 权重 / tokenizer / 数据 / 首轮结果 | `/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129` |
| 学习率扫描 checkpoint / 日志 / 原始生成 | `/data_fs/zhangyuxuan/RavenMeZO/studies/llama_pair_sweep_20261129` |
| APIGen 原始数据 / 划分 / 基线结果 | `/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130` |
| 精确曲率结果 / 大型特征向量 | `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_exact_20261129` |

环境入口为 `source scripts/hd1_env.sh`（hd-4 也使用此文件）；Python 3.10、torch 2.6.0+cu124、transformers 4.51.0。该脚本默认 MODEL_DIR / DATA_DIR 指向旧 TinyLlama，Llama 配对任务应使用配对入口或显式指定上述配对目录。代码和环境、小型编译缓存位于 `/data`，大文件及下载缓存位于 `/data_fs`。

训练入口：`llama_pair/train.py`、`model.py`、`zo_optimizer.py`；评估：`llama_pair/evaluate.py`；排队：`llama_pair/sweep.py`；精确几何：`llama_pair/loop_geometry_exact.py`。原 TinyLlama 四组路径位于 `raven_mezo/`，梯度公式在根 README。

排队使用 tmux，每 180 秒检查，连续两次同时满足：无 GPU 计算进程、显存 ≤256 MiB、利用率 ≤5%，且未被本队列存活任务预留；启动前再查一次。低显存占用不等于空闲。FO 使用两卡 FSDP，MeZO 使用一卡；显存比较须说明卡数，普通 AdamW 状态会显著增加 MeZO 显存。

本地 `results/llama_pair_sweep_20261129/final_snapshot_20261130_1804.json` 保存最终配置、生成摘要、CE、梯度统计和几何摘要；逐步梯度日志的对应文件见该目录 README。曲率完整摘要与样本贡献在 `results/hd4_loop_geometry_exact_20261129/snapshot_20261130_0939.json`；大型向量只在服务器，形如 `loops_16/all_top_direction.pt`。

配对实现、诊断代码、最新实验结果和本说明一起归档在本仓库。大型 checkpoint、模型和原始生成仍保留在服务器。新 session 先看 `git status`，保留后续新增的本地工作，不要直接重置工作区。
