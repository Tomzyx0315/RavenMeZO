# RavenMeZO 交接说明

更新于 2026-11-30。当前重点是 **GSM8K 微调中的 MeZO 与 full FO，以及循环次数和优化几何的关系**。

## 从这里接续

实际仓库是 `/Users/tomzyx0315/Desktop/github2/RavenMeZO`，GitHub 为 [Tomzyx0315/RavenMeZO](https://github.com/Tomzyx0315/RavenMeZO)，分支 `codex/raven-mezo`。当前聊天的工作目录仍可能是相邻的 `HybridOp`；那是此前 FineWeb-Edu 从头预训练项目，不要混用代码、模型和结果。

先读这三份已有记录即可：

- [Llama 配对最终结果](../results/llama_pair_sweep_20261129/README.md)：24 组配置、72 个 epoch checkpoint 的评估全部完成。
- [配对模型与数据协议](../llama_pair/README.md)：模型版本、架构、训练和生成评估设置。
- [精确曲率结果](../results/hd4_loop_geometry_exact_20261129/README.md)：最终有效秩、异常样本及测量解释。

截至 11 月 30 日 18:04 的检查，hd-4 队列已完成，8 张 GPU 均空闲。这是历史快照；新任务启动前重新检查。最近只整理结果和讨论文献，没有新增已排队实验。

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
| 精确曲率结果 / 大型特征向量 | `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_exact_20261129` |

环境入口为 `source scripts/hd1_env.sh`（hd-4 也使用此文件）；Python 3.10、torch 2.6.0+cu124、transformers 4.51.0。该脚本默认 MODEL_DIR / DATA_DIR 指向旧 TinyLlama，Llama 配对任务应使用配对入口或显式指定上述配对目录。代码和环境、小型编译缓存位于 `/data`，大文件及下载缓存位于 `/data_fs`。

训练入口：`llama_pair/train.py`、`model.py`、`zo_optimizer.py`；评估：`llama_pair/evaluate.py`；排队：`llama_pair/sweep.py`；精确几何：`llama_pair/loop_geometry_exact.py`。原 TinyLlama 四组路径位于 `raven_mezo/`，梯度公式在根 README。

排队使用 tmux，每 180 秒检查，连续两次同时满足：无 GPU 计算进程、显存 ≤256 MiB、利用率 ≤5%，且未被本队列存活任务预留；启动前再查一次。低显存占用不等于空闲。FO 使用两卡 FSDP，MeZO 使用一卡；显存比较须说明卡数，普通 AdamW 状态会显著增加 MeZO 显存。

本地 `results/llama_pair_sweep_20261129/final_snapshot_20261130_1804.json` 保存最终配置、生成摘要、CE、梯度统计和几何摘要；逐步梯度日志的对应文件见该目录 README。曲率完整摘要与样本贡献在 `results/hd4_loop_geometry_exact_20261129/snapshot_20261130_0939.json`；大型向量只在服务器，形如 `loops_16/all_top_direction.pt`。

配对实现、诊断代码、最新实验结果和本说明一起归档在本仓库。大型 checkpoint、模型和原始生成仍保留在服务器。新 session 先看 `git status`，保留后续新增的本地工作，不要直接重置工作区。
