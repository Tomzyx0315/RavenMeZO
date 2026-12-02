# MeZO implementation audit — 2026-12-01

核验范围为当前 APIGen 使用的 `llama_pair.train.mezo_batch`，覆盖普通 Llama-3.2 与固定 4 loops 循环版。核心更新与官方实现数值一致；发现值得继续验证的差异是有限差分步长的误差，以及训练预算/学习率日程与原文不同。

## 官方实现对照

从 [官方 trainer.py](https://github.com/princeton-nlp/MeZO/blob/main/large_models/trainer.py) 提取 `zo_perturb_parameters`、`zo_forward`、`zo_step`、`zo_update` 的原始 AST，直接执行，未重写这些函数。只接入同一个答案 token-mean 目标、固定随机 seed 和学习率。上游旧版 Trainer 依赖不参与加载。

真实模型对照使用正式训练第一个 global batch 的全部 16 条样本、同一模型权重和随机初态，epsilon=1e-3、测试 LR=1e-6。测试 LR 是独立核验值；实际训练第一步还受 warmup 缩放。运算在 hd-4 CPU FP32 上完成，不使用 GPU，也不等同于逐位重放 CUDA 上的随机方向。

| 模型 | 我们的方向导数 | 官方方向导数 | 更新向量相对 L2 差异 | 参数最大绝对差异 |
|---|---:|---:|---:|---:|
| dense | -38.63172079 | -38.63177107 | 0.00145% | 2.38e-07 |
| recurrent | 90.21793225 | 90.21804622 | 0.00070% | 2.38e-07 |

微小差异来自 FP32 乘加顺序。两边都是全 batch 一个 Gaussian 方向、正负差分除以 2 epsilon，再以 SGD 减去该系数乘方向；没有多乘 batch size，也没有额外除以参数量。

- CPU 随机方向逐参数一致；正负探测后的参数恢复相对误差约 6.1e-8。
- 官方 `utils.py` 的答案 loss 与我们的标签移位、mask、token-mean 归一化对照完全一致；梯度最大绝对差异 1.86e-09。
- 真实模型全词表投影与仅答案位置投影的 CE 差异低于 2e-7；重复前向及 train/eval 前向差异均为零。
- 官方探测使用 `eval()`，我们的训练入口维持 `train()`。当前模型 dropout=0、固定 4 loops 且随机初态在探测间配对，因此本轮不受影响。未来若引入非零 dropout，这处差异需要改正。
- 当前所有参数均可训练；官方仅枚举 requires_grad 参数与我们枚举全部参数在本轮等价。

## 差分步长：与精确方向导数对照

在发布的原始 checkpoint 上，用两条固定短训练样本（行索引 21138、29645，共 34 个答案 tokens）反传求精确 g·z，再用中心差分估计。每模型三个独立方向；以下为 |FD−g·z|/|g·z|，不是完整 ZO 梯度向量的相对误差。

| 模型 | 方向 seed | 精确 g·z | epsilon=1e-3 误差 | epsilon=1e-4 误差 |
|---|---:|---:|---:|---:|
| dense | 12345 | 14.550033 | 13.384% | 0.291% |
| dense | 1012348 | 9.340175 | 24.754% | 0.286% |
| dense | 2012351 | -4.467123 | 7.362% | 0.201% |
| recurrent | 12345 | 168.967513 | 23.129% | 0.382% |
| recurrent | 1012348 | -151.249984 | 18.150% | 0.198% |
| recurrent | 2012351 | 62.160594 | 34.733% | 0.487% |

这说明 epsilon=1e-3 的差分偏差值得调参，不能直接把官方常用值视为本模型的充分小步长。以上只覆盖一个两样本目标，尚不足以把生成性能差距归因于 epsilon；epsilon 变小也不会消除单随机方向估计本身的方差。

## 与论文实验协议的差异

[MeZO 原文 E.3 / Table 16](https://arxiv.org/html/2305.17333v3) 的 OPT 实验使用 MeZO 20,000 步、恒定学习率、batch 16、epsilon=1e-3；FO 使用 5 epochs。我们这轮按用户选定的首轮扫描预算，FO/MeZO 都只跑 1 epoch / 3,638 步，3% warmup 后线性衰减。原文 OPT 的全参 MeZO 学习率网格为 1e-7 / 1e-6（部分任务加入 5e-7），我们为 3e-7 / 1e-6 / 3e-6 / 1e-5。

因此本轮结论是当前模型、APIGen 任务及同 epoch 预算下 FO 明显领先；尚未复现原文的预算。APIGen 两个初始模型的严格调用匹配均为 0，输出协议需要学习。现有证据不能判定步数、扰动幅度和任务迁移分别贡献了多少差距。

后续优先用多个 batch/checkpoint 复核 epsilon，再比较同设置下 1e-3 / 1e-4 的训练；随后单独检验恒定学习率与更长步数，避免同时改多项后无法归因。本次只新增诊断，没有修改正在训练的代码或队列。

## 复现与记录

- `real.json`：真实模型完整 batch 官方更新对照、三档 epsilon 的第一方向检查。
- `extra_dense.json` / `extra_recurrent.json`：两个额外方向。
- `toy.json`：两种小架构、两个方向的官方更新对照。
- `objective.json`：官方答案 loss 函数对照。
- `source_hashes.json`：本次参考源码与诊断脚本 SHA-256。
- 诊断脚本及官方源码：[diagnostics/mezo_audit_20261201](../../diagnostics/mezo_audit_20261201)。
- 服务器结果：`/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_audit_20261201`。

执行真实模型核验：在项目环境中设置 `CUDA_VISIBLE_DEVICES=""`，运行 `python diagnostics/mezo_audit_20261201/audit_mezo.py --real --output <result.json>`；额外方向运行同目录 `extra_directions.py --family dense|recurrent --output <result.json>`。

同次检查的所有学习率验证 CE 见 [CE 汇总](ce_summary.md)；原始快照为 `ce_snapshot.json`。
