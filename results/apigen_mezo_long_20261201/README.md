# APIGen MeZO 长训 — 2026-12-01

最新结果（2026-12-02 10:06）见 [APIGen 汇总](../apigen_update_20261202/README.md)：首轮扫描和八组几何诊断完成，两组长训完成训练，循环版剩余生成评估仍在运行。以下启动时状态为历史记录。

用户选择两个模型均从作者发布的原始权重重新开始。普通 Llama 与固定 4 loops 循环版各一组，SGD、恒定 LR=3e-6、epsilon=1e-4、20,000 步（约 5.50 epochs），无 warmup、无 momentum、weight decay 和 clipping 均为 0。LR 按首轮最低验证 CE 选择；循环版首轮生成调用准确率最好的 LR 是 1e-6，不能混称为同一最优标准。

沿用原 APIGen-60k 划分（58,204 train / 512 dev / 1,024 test）、global batch 16、microbatch 1、FP32/TF32 off、数据 seed 42、state seed 23817、ZO seed 12345。每个 global batch 一个全参数 Gaussian 方向。测试集继续不使用。

每 1,000 步及各 checkpoint 计算全部 dev 的答案 token-mean CE；第 3,638 / 8,000 / 12,000 / 16,000 / 20,000 步保存模型。训练完成后，复用现有 worker 对这五个 checkpoint 逐一评估全部 512 dev 的生成调用匹配和格式合规率，生成参数仍为 greedy、512 tokens、state seed 98412、无预填充或语法限制。3,638 步 checkpoint 保留了与首轮同数据量的对照点，但学习率日程和 epsilon 已不同，不能用它单独归因 epsilon 的影响。

## 代码与队列

- 训练：[long_train.py](../../llama_pair/apigen/long_train.py)，复用已核验的 `mezo_batch`、验证和 checkpoint 写入；MeZO 前向使用 eval 模式。原扫描代码未修改。
- 调度：[long_run.py](../../llama_pair/apigen/long_run.py)。每模型一张 GPU；沿用每 180 秒两次空闲确认（无 GPU 进程、显存 ≤256 MiB、利用率 ≤5%），启动前再查一次。记录存活任务的 GPU 预留。
- 为避免两个队列争抢 GPU，先等待原扫描的全部 16 个任务派发完毕，再使用未被原队列存活任务预留的空闲卡。原任务仍可同时训练；无需等它们全部结束。
- 原队列或新任务失败时停止新派发。代码摘要和验证记录须与固定计划一致；tmux 会话 `apigen-mezo-long-queue` 不依赖 Mac 保持在线。
- 启动：[hd4_apigen_mezo_long.sh](../../scripts/hd4_apigen_mezo_long.sh)。训练中断会在完整 optimizer step 后保存；明确恢复时保留数据顺序和随机方向序列。

5 项 CPU 检查通过：两种架构连续训练与中断恢复后的参数逐位一致，恒定 LR、跨 epoch 数据/方向序列、checkpoint 配置拒绝、队列前序任务/预留规则。复用原扫描已通过的真实模型显存检查；模型和梯度估计器相同，epsilon 不改变张量形状。

- 服务器代码/环境：`/data/zhangyuxuan/RavenMeZO`。
- checkpoint、日志和生成结果：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_mezo_long_20261201`。
- 本地 `plan.json` 固定配置和代码摘要，`passed.json` 保存验证依据，`startup_status.json` 为启动时队列状态。

## 公平比较与有效维度问题

首轮是同初始模型、数据顺序、目标、batch 和 optimizer steps 下的 FO-Adam / MeZO-SGD 比较；每种方法各扫四个 LR。它不是同 FLOPs/GPU-hours 或两种方法均充分收敛后的比较。长训将额外改变 epsilon、学习率日程及预算，结果应同时按步数和已记录运行时间展示。

[MeZO Section 4](https://arxiv.org/html/2305.17333v3) 的条件是某个参数邻域内 Hessian 的上界具有低有效秩，结论仍允许相对 SGD 慢约 r 倍。已有 GSM8K 的点态 GGN 结果不能直接外推 APIGen，也不是该邻域条件的验证。性能差距可说明当前模型/任务下的实用收益有限，尚不能单凭它判定有效秩大或定理失效。

下一项几何诊断建议固定 APIGen 训练子集，在原始、FO 和 MeZO checkpoint 上比较 tr(G)/lambda_max(G)，并同时测梯度方向曲率 kappa_g=g^T G g/||g||^2。理想 Gaussian ZO 在局部二次近似下的曲率代价相对精确梯度为 Q_G=2+tr(G)/kappa_g；这比只报告秩更贴近更新代价，但 G 仍只是 PSD GGN 代理。结合相同样本上的 FO-SGD / ZO 一步 loss 变化，才能区分随机方向代价、有限差分偏差和 Adam 预条件的影响。后续 [APIGen 几何诊断](../apigen_geometry_20261201/README.md) 已排队，包含两组长训终点，尚无测量结果。
