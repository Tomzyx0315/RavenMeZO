# APIGen 学习率扫描 — 2026-12-01

用户选择先扫 **1 epoch**，FO 使用 Adam，MeZO 使用无动量 SGD。普通 Llama 与固定 4 loops 循环版各 8 组，共 16 组；每组从各自发布的原始 checkpoint 独立开始。

| 方法 | 优化器 | 每个模型的峰值学习率 |
|---|---|---|
| Full FO | Adam | 1e-6、3e-6、1e-5、3e-5 |
| MeZO | SGD，momentum=0 | 3e-7、1e-6、3e-6、1e-5 |

首批优先 FO 3e-6、MeZO 1e-6，再逐步分配其余配置。

## 共同设置

- 原版 APIGen，沿用已固定的 58,204 train / 512 dev / 1,024 test；test 不用于本轮选择。
- 1 epoch / 3,638 optimizer steps；global batch 16、microbatch 1。最后一个 batch 按既有确定性数据流补齐，因此总计处理 58,208 条。
- FP32，TF32 关闭；3% warmup 后线性衰减。weight decay=0，不做梯度裁剪。
- Adam betas=(0.9,0.999)、epsilon=1e-8；实际调用 `torch.optim.Adam`。
- MeZO 扰动 epsilon=1e-3，一个全局 batch 共用一个 Gaussian 方向和一对正负探测，无 norm matching。
- 训练 seed=42、随机初态 seed=23817、ZO 方向 seed=12345；同一模型的各组数据顺序和随机初态配对。
- 只监督最终输出中的调用 JSON 和 EOS；prompt 不计 loss，无中间监督。
- 第 1,819 / 3,638 步保存模型及优化器状态、计算全部 dev 的 CE；训练后对两个 checkpoint 各评估全部 512 dev。
- 生成与原始模型基线相同：相同 prompt、greedy、最多 512 tokens、无答案预填充或语法约束，state seed=98412。主指标为完整调用严格匹配；另报 JSON 提取后的格式和调用匹配。

FO 使用双卡 FSDP，并逐 transformer block 重算激活；所有四轮仍完整反传。MeZO 使用单卡。CPU 检查比较重算前后的 loss、全参数梯度和 Adam 更新；双卡检查再验证共享循环层的梯度、参数更新与 checkpoint 恢复。Raven 的可变层索引在重算入口转为固定整数，避免重算保存的参数被后续层原地修改。

## 队列与文件

队列位于 hd-4，tmux 名为 `apigen-sweep-queue`。沿用既有规则：每 180 秒检查一次，连续两次满足无 GPU 计算进程、显存 ≤256 MiB、利用率 ≤5%，且没有被存活队列任务预留；启动前再次确认。每个任务独立 tmux，全部配置与代码 SHA 固定。任何验证或任务失败时停止派发新任务，已运行任务继续。

- 代码、环境：`/data/zhangyuxuan/RavenMeZO`。
- 数据：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130/data`。
- 新 checkpoint、日志和结果：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_sweep_20261201`。
- `plan.json`：完整配置及队列顺序；`setup/`：验证记录、队列日志和启动记录。
- `runs/<job_id>/train/`：逐步 loss、梯度范数、时间、显存和 checkpoint；`evaluations/step_*/`：逐题生成和汇总。
- 启动入口：`bash scripts/hd4_apigen_sweep.sh`；工作流实现为 `llama_pair/apigen/sweep.py`。

32 项 CPU 检查及双卡 FSDP 梯度/恢复检查均通过。实际模型对最长输入（1,908 tokens）和最长答案（1,254 个监督 tokens，输入 1,464 tokens）分别连续更新两步，覆盖初始化后的 Adam 状态：

| 方法 | 普通版峰值 GiB | 循环版峰值 GiB |
|---|---:|---:|
| FO Adam，双卡每卡 | 14.39 | 15.59 |
| MeZO SGD，单卡 | 7.55 | 7.13 |

表中为 PyTorch 已分配显存峰值，不含缓存预留。四组 loss/梯度均为有限值，无显存溢出。00:21–00:22 首批 5 组已启动并正常写出训练指标，另 11 组等待资源；同一模型的初始 dev CE 在各组间一致。验证记录及固定计划已保存至 `results/apigen_sweep_20261201/`。历史 [zero-shot 基线](../results/apigen_baseline_20261130/README.md) 的数据划分、生成逻辑与评分保持一致。
