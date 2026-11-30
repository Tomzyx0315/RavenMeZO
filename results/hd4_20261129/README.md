# hd-4：MeZO 局部曲率诊断与 GSM8K 评测修正

2026-11-29。三个 checkpoint 分别使用 GPU 0、1、2，全部正常完成。每个 checkpoint 测两个固定训练 batch（各 16 条），每批 16 个 Gaussian 方向，共 96 个方向。模型固定 4 loops，随机初态固定；诊断不保存更新后的权重。

## 梯度很大，但曲率代价较小

所有更新都从各自 checkpoint 原参数出发，使用原始 MeZO epsilon=1e-3 和假设更新学习率 1e-5（原训练峰值，非最终 step 的学习率）。真实梯度来自完整 FO。

| Checkpoint | 相对梯度误差中位数 | 一阶预测变化均值 | 对称曲率代价均值 | 实际 loss 变化均值 | 代价 / 一阶收益 | 下降方向数 |
|---|---:|---:|---:|---:|---:|---:|
| 发布 checkpoint | 18031 | -8.625e-04 | 7.798e-05 | -7.824e-04 | 9.0% | 30/32 |
| Full FO 最终 | 17863 | -3.608e-04 | 5.061e-05 | -3.099e-04 | 14.0% | 29/32 |
| MeZO 最终 | 17659 | -4.257e-04 | 8.257e-05 | -3.437e-04 | 19.4% | 29/32 |

相对梯度误差为 `||g_hat-g||/||g||`；一阶预测为 `-eta * dot(g,g_hat)`；对称曲率代价为 `[L(theta+eta*g_hat)+L(theta-eta*g_hat)-2L(theta)]/2`。
随机单位方向的平均曲率约 1.9e-5–4.5e-5；真实梯度单位方向约 61–264（FO 差分 scale=1e-4）。前者约为后者的 0.7e-7–5e-7。
因此，巨大的欧氏更新主要发生在比梯度方向平坦得多的方向上。这支持局部各向异性曲率解释，但不直接测量论文要求的邻域 Hessian 上界的有效秩。
`trace_over_gradient_curvature_proxy` 只用于记录有限差分 trace / 梯度方向曲率之比，不报告为真实有效秩。

![局部曲率诊断](curvature_diagnostic.png)

## 有限差分幅度

同一方向，将有限差分系数与精确 FO 方向导数比较。相对 RMSE 为 `sqrt(sum((c_fd-c_exact)^2)/sum(c_exact^2))`。

| Checkpoint | epsilon=1e-3 | epsilon=1e-4 |
|---|---:|---:|
| 发布 checkpoint | 13.24% | 0.47% |
| Full FO 最终 | 14.47% | 0.23% |
| MeZO 最终 | 17.31% | 0.53% |

此处只是离线诊断，没有更改或重跑原训练。降低差分误差也不会消除随机方向造成的巨大欧氏梯度误差。

## GSM8K 生成评分修正

旧评分在没有 #### 时取整段输出的最后一个数字。模型常在完成当前题后继续生成新的 `Question:`，导致答案被后续题目的数字覆盖。
新规则只评分首个下一题标题之前的文本，支持普通及 Markdown 标题形式；规则不使用参考答案。同一批原始生成文本直接重评分，不重采样。

| 模型 | 原分数 / 64 | 重评分 / 64 |
|---|---:|---:|
| 发布 checkpoint | 7 | 23 |
| Full FO | 5 | 24 |
| Truncated | 7 | 17 |
| MeZO | 5 | 20 |
| Hybrid | 3 | 11 |

原始 raw metrics 保留。验证 CE 不受这次修正影响；这里仍只有固定 64 道 dev 题，不是官方 test 全量准确率。`raven_mezo.evaluate` 后续采用 `next_question_v1` 评分，原始生成仍完整保存。

## 数据和模型来源

- 训练数据包含完整自然语言解题步骤、算式标注和 #### 最终答案；问题 prompt 被 mask。抽查 64 条重新 tokenization 与已有数据逐项一致，EOS=2。见 `data_audit.json`。
- [GSM8K 官方说明](https://huggingface.co/datasets/openai/gsm8k/blob/main/README.md)明确包含多步解题过程，不能把它理解为仅“题目 + 最终数字”。
- 固定 revision 的 [Raven 模型卡](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-4/blob/80ae03166c4a3783ae74c8c17226974790a1dd19/README.md)标注 Nemotron-CC-Math-v1，并说明不是 instruction 模型。
- [论文 §4.3.2](https://arxiv.org/html/2511.07384v1#S4.SS3.SSS2)对应数学继续预训练实验使用约 50B token。该模型由 TinyLlama 3T base 改造成循环模型后继续训练，不是未经数学适配的 checkpoint。single-/two-phase SFT 数据混合版本是另一组实验。
- 未找到该 checkpoint 经过 instruction SFT 或 RL 的证据；领域继续预训练与 instruction SFT/RL 应区分。

## 验证与存储

- 所有 batch 的重复 baseline loss 完全一致；每次探测从精确参数快照出发，最终权重逐位相同，baseline loss 完全恢复。
- 本次每卡 peak allocated memory 为约 11.93 GiB。
- 7 个针对诊断、数据对齐、生成缓存一致性及下一题污染的测试通过；见 `test_results.log`。
- 代码和复用 awm 的新环境：`/data/zhangyuxuan/RavenMeZO`。诊断结果：`/data_fs/zhangyuxuan/RavenMeZO/diagnostics/hd4_20261129`。
- `curvature_summary.json` 为统计，`initial/full/mezo/measurements.jsonl` 为逐方向原始值，`gsm8k_rescored.json` 为完整逐题评分对照。
