# APIGen FO-Adam / MeZO-SGD 扫描

最新结果（2026-12-02 10:06）见 [APIGen 汇总](../apigen_update_20261202/README.md)：首轮扫描和八组几何诊断完成，两组长训完成训练，循环版剩余生成评估仍在运行。以下启动时状态为历史记录。

**10:11 更新：9 组完整完成、4 组训练中、3 组待启动。循环版 FO 1e-5 达到 79.69%；已完成的 MeZO 最好为 1.95%。循环版 MeZO 1e-5 出现明显失稳。** [最新分数、训练进度与梯度日志](update_20261201_1011.md)。

2026-12-01。16 组独立微调（2 个模型 × 2 种方法 × 4 个学习率），每组先跑 1 epoch / 3,638 步。完整协议见 [扫描设置](../../docs/apigen_sweep.md)。

| 方法 | 每个模型的学习率 |
|---|---|
| Full FO + Adam | 1e-6、3e-6、1e-5、3e-5 |
| MeZO + SGD | 3e-7、1e-6、3e-6、1e-5 |

沿用原版 APIGen 的 58,204 train / 512 dev / 1,024 test；batch=16、microbatch=1、seed=42、FP32，3% warmup 后线性衰减。MeZO epsilon=1e-3、单全局 batch 方向、无动量。每组从发布的原始模型独立开始，循环版固定 4 loops。第 1,819 / 3,638 步保留 checkpoint，两个 checkpoint 都评估完整 dev。

## 验证与运行

32 项 CPU 检查以及双卡 FSDP 完整梯度、Adam 更新、checkpoint 恢复检查通过。真实模型均在最长输入和最长答案上连续更新两步后通过。下表为 PyTorch 已分配显存峰值，不含缓存预留。

| 方法 | 普通版峰值 GiB | 循环版峰值 GiB |
|---|---:|---:|
| FO Adam：双卡、逐层激活重算，每卡峰值 | 14.39 | 15.59 |
| MeZO SGD：单卡 | 7.55 | 7.13 |

00:21–00:22（北京时间）首批启动 5 组，剩余 11 组在队列中：

| GPU | 任务 |
|---|---|
| 0,1 | recurrent FO Adam 3e-6 |
| 2,3 | dense FO Adam 3e-6 |
| 4 | recurrent MeZO SGD 1e-6 |
| 5 | dense MeZO SGD 1e-6 |
| 6,7 | recurrent FO Adam 1e-5 |

首批五组均已写出实际训练步，loss 和梯度范数全部有限；同一模型各组的初始 dev CE 一致。检查快照见 `startup_snapshot.json`。

队列 tmux 会话：`apigen-sweep-queue`。每 180 秒检查、连续两次空闲后派发；已有任务在训练与评估之间继续预留自己的 GPU。任务失败时停止新增派发，已有任务继续。

## 文件

服务器 study：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_sweep_20261201`。

- `plan.json`：固定配置、顺序、数据与代码 SHA。
- `acceptance_summary.json`：真实最长样本的耗时与显存。
- `cpu_tests_passed.json` / `tiny_adam_checkpoint_passed.json`：验证记录。
- 服务器 `setup/source_20261201.tar.gz`：与计划 SHA 一致的源码快照。
- 服务器 `runs/<job_id>/train/metrics.jsonl`：逐步 loss、梯度范数、耗时与显存；相邻 `step_*/` 为 checkpoint。
- 服务器 `runs/<job_id>/evaluations/step_*/`：逐题生成、调用匹配和格式诊断。

本页记录启动状态，最终成绩待训练与评估完成后汇总。原始 [zero-shot 基线](../apigen_baseline_20261130/README.md) 已完成。

2026-12-01 10:41：[所有学习率验证 CE](../mezo_audit_20261201/ce_summary.md)；[官方 MeZO 实现及差分步长核验](../mezo_audit_20261201/README.md)。

后续两组 [MeZO 20,000 步长训](../apigen_mezo_long_20261201/README.md) 已排队，从原始权重重新开始，恒定 LR=3e-6、epsilon=1e-4。
