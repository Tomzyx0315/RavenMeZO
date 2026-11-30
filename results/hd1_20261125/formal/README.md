# Raven-TinyLlama / GSM8K：首轮正式结果

> 2026-11-29：下表生成正确数使用旧规则，受模型续写下一道题影响。已保留原记录，并提供[统一停止规则的重评分](../../hd4_20261129/README.md)。验证 CE 不受影响。

2026-11-25，hd-1，seed42。四组均完成 1,306 步（3 epochs），退出码 0；最终 checkpoint 已保留。

固定 4 loops；两卡、全局 batch 16；FP32；SGD，lr=1e-5，3% warmup 后线性衰减。
ZO 每个全局 batch 一个 Gaussian 方向，epsilon=1e-3，lambda=1，不做 norm matching。
Hybrid 为前三轮局部 ZO + 末轮 FO，不补早期 prelude 梯度。

## 验证结果

验证 loss 使用全部 512 条 dev；生成正确数使用固定 64 题，greedy、最多 256 个新 token。
初始 loss 1.169402，正确数 7/64。官方 test 尚未评测。

| 方法 | 最终 dev loss | 正确数 / 64 | 峰值 allocated GiB | 中位秒 / 更新 |
|---|---:|---:|---:|---:|
| Full FO | 0.857695 | 5 | 12.144 | 1.236 |
| Truncated | 0.912953 | 7 | 8.878 | 0.860 |
| MeZO | 0.858261 | 5 | 3.641 | 0.944 |
| Hybrid | 0.867750 | 3 | 8.891 | 1.341 |

MeZO 的最终 dev loss 接近 Full FO；Hybrid 比 truncated 低 0.045203。
从第 200 步起，MeZO 与 Hybrid 在各验证点都低于 truncated；Full FO 始终最低。MeZO 与 Hybrid 的相互排序有变化。
64 题的生成准确率未同步改善。显存为日志中训练步的峰值 allocated memory；步耗时不含验证和保存。

## 梯度统计

下表为全参数更新梯度的 L2 范数，统计全部 1,306 步。没有梯度裁剪。

| 方法 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|
| Full FO | 7.311 | 10.618 | 14.212 |
| Truncated | 6.261 | 8.142 | 10.774 |
| MeZO | 162472.519 | 456321.174 | 952166.082 |
| Hybrid | 35700.770 | 109778.293 | 189298.547 |

Hybrid 共享参数的末轮 FO 范数中位数：4.731；加入的 ZO 范数中位数：35700.769。
同一步 ZO/共享 FO 范数比的中位数：7352.117。
这些是训练时实际使用的梯度范数，不是 ZO 相对真梯度的误差或信噪比；本轮没有独立的精确前三轮梯度/夹角诊断结果。
四组 loss、梯度范数全程有限。

## 文件

- `results_snapshot.json`：四组完整超参数、逐步训练/验证指标、初始及最终逐题预测、完成状态。
- `summary.json`：验证曲线、运行统计和一致性核对。
- `gradient_summary.json`：梯度各字段的定义、分位数、ZO/FO 范数比与 SGD 更新范数。

逐步梯度原始值位于 `results_snapshot.json` 的 `runs.<mode>.metrics` 中；`event=train` 的每条记录对应一个 optimizer step。
模型、checkpoint 和训练数据留在服务器，不纳入 Git。
