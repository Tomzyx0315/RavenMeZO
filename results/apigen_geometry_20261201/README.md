# APIGen checkpoint geometry — 2026-12-01

最新结果（2026-12-02 10:06）见 [APIGen 汇总](../apigen_update_20261202/README.md)：首轮扫描和八组几何诊断完成，两组长训完成训练，循环版剩余生成评估仍在运行。以下启动时状态为历史记录。

用户要求比较原始、FO 和 MeZO checkpoint 的有效维度、梯度方向曲率及实际单步下降量。普通 Llama 与固定 4 loops 循环版各四个状态，共八组：

| 状态 | checkpoint |
|---|---|
| 原始模型 | 作者发布的固定 revision |
| FO | Adam，LR=3e-6，第 3,638 步 |
| MeZO 首轮 | SGD，LR=3e-6，epsilon=1e-3，第 3,638 步 |
| MeZO 长训 | SGD，恒定 LR=3e-6，epsilon=1e-4，第 20,000 步，完成后自动测量 |

前两种微调状态固定相同步数和学习率配置，不逐模型选择不同的最佳 checkpoint。长训终点是额外的收敛状态比较，预算不同。完整路径、源代码摘要、样本 ID 见 `plan.json`；加载微调 checkpoint 时验证模型、数据和步数，记录权重文件 SHA-256。

## 同一诊断目标

按固定 seed=20261201 从 APIGen train 均匀抽取 32 条，所有模型/状态共用。按 seed=20261202 从 dev 抽取另外 32 条，仅用于记录单步更新后的迁移效果，不用它选择学习率。标签仍只监督答案，目标为全部有效答案 token 的平均 CE。没有按长度或结果筛选样本：所抽 train 最长输入 803 tokens、最多 154 个答案 tokens；dev 最长输入 1,000 tokens。初态 seed 分别为 23817 / 98412，并在所有探测间固定。

这里的梯度、曲率和单步试验针对这个固定 32 条样本目标；它不是实际训练的 batch=16 轨迹重放，也不是整个 APIGen 分布的谱。

## 曲率

复用已验证的 forward AD JVP + reverse AD VJP，测全参数点态 GGN `G=J^T C J`，不通过有限差分估计谱。两种模型均使用 math SDPA、FP32 权重/切向量、FP64 CE/曲率汇总，TF32 关闭；反传按 block 重算。

- 两个独立起点的幂迭代，每个最多 128 次；检查残差 <0.005、Rayleigh 相对变化 <1e-4、两起点结果差 <1%。
- 去除主方向后的 trace 探测从 64 个开始，最多 256 个，目标相对 Monte Carlo SE ≤2.5%。
- 报告 trace、最大特征值、`r_G=tr(G)/lambda_max(G)`、条件于固定样本和特征值估计的 trace Monte Carlo 区间，以及逐样本曲率贡献。
- 精确 AD 测 `kappa_g=g^T G g/||g||^2`，并报告 `Q_G=2+tr(G)/kappa_g`。对于理想单方向 Gaussian ZO，`E[ghat^T G ghat]=||g||^2 tr(G)+2g^T Gg`，所以 Q 是与精确梯度比较的局部 GGN 二次代价比。
- 另用单位梯度方向、半径 1e-3/3e-3/1e-2/3e-2 的 loss 中心差分记录实际 Hessian Rayleigh 的近似值。它们保留为步长敏感性诊断，不混入 GGN 谱，也不称为精确 HVP。

每个测量均检查 forward/reverse 导数、JVP/VJP 二次型和原始 logits 一致性。谱未收敛或 trace 精度未达标时保留原始结果并明确标记 `spectral_checks_passed=false`；不会把它展示为已验证的有效秩。数值一致性或运行错误会停止后续新派发。

## 实际单步下降量

每一次探测都从同一个 checkpoint 的精确 CPU 权重备份开始，结束或异常后恢复，不累积更新。

- **FO-SGD**：用精确梯度，LR={1e-6,1e-5,1e-4,1e-3,1e-2}。这用于隔离梯度估计器，不重放 FO 训练的 Adam 历史状态。
- **理想单方向 ZO**：用反传得到的精确 `g·z` 给随机方向评分。
- **MeZO**：同一个随机方向，分别用 epsilon=1e-3 / 1e-4 两点差分评分。

后三种方向更新共用 16 个独立 Gaussian 方向，参数顺序和随机数重放方式与训练相同，LR={1e-7,3e-7,1e-6,3e-6,1e-5}。每次仍只用一个方向；16 次是独立诊断重复，不是把训练改成 K=16。

保存每次的 train/dev CE 变化、更新范数、一阶与 GGN 二次近似预测，并按方法/学习率汇总均值、Monte Carlo SE、下降比例及非有限结果数。有限差分误差同时报告逐方向值和跨方向 relative RMSE。这样能区分随机方向本身的代价、差分偏差、以及同 batch 下降能否迁移到额外样本。

## 排队和复现

8 项 CPU 检查通过，包括两种架构与训练前向/梯度的一致性、JVP/VJP、与显式矩阵的谱对照、直接单步更新、异常后恢复、统计汇总及队列依赖。获得空闲 GPU 后，每种架构先在完整固定样本上执行真实模型数值/显存预检，成功后进入正式测量。

- 队列 tmux：`apigen-geometry-queue`。
- 等原扫描和两组长训全部派发后取空闲卡，保留存活训练任务的 GPU 预留；最多同时两组诊断。长训 checkpoint 未完成时自动等待。
- 每 180 秒检查，连续两次无 GPU 进程、显存 ≤256 MiB、利用率 ≤5%，启动前再次确认；每组单卡。
- 实现：[geometry.py](../../llama_pair/apigen/geometry.py)、[geometry_queue.py](../../llama_pair/apigen/geometry_queue.py)。启动：[hd4_apigen_geometry.sh](../../scripts/hd4_apigen_geometry.sh)。
- 服务器代码/环境：`/data/zhangyuxuan/RavenMeZO`。
- 日志、谱向量和结果：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_geometry_20261201`。
- 本地 `plan.json` / `passed.json` / `startup_status.json` 保存固定协议、检查依据及启动状态。当前尚无正式测量结果。

G 是点态 PSD 曲率代理；这组实验检验低有效维度解释在 APIGen 上是否有经验支持，不直接验证 MeZO 定理要求的邻域 Hessian 上界条件。
