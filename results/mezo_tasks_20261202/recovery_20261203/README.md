# FO 学习率扩展和断点恢复

2026-12-03，用户要求补齐 FO 学习率和中断实验。两模型、两任务的 FO 网格扩展为 **1e-6、3e-6、1e-5、5e-5、8e-5**。保留原数据划分、seed、Adam、global batch 8、5 epochs（625 steps）、线性衰减、clip norm 1 和 checkpoint 选择规则。MeZO 配置及正在运行的轨迹保持原样。

普通版 SST-2 FO 1e-5 从第 500 步恢复，继续到 625 步；不从头重训。恢复前读取完整权重及两份 Adam 状态：1,498,482,688 个模型参数均为有限值，每份优化器包含 749,241,344 个分片参数，所有状态步数均为 500。

## 保存修复

原失败发生在不同 rank 写入大文件时，其他 rank 在 NCCL barrier 等待超过 600 秒。新保存流程先完成 GPU 参数收集及同步，再写 checkpoint，磁盘写入与旧 checkpoint 清理期间通过独立的 Gloo CPU 通信组等待（上限一小时）。加载原始模型或恢复文件时也使用 CPU 同步，避免较快 rank 提前进入 GPU 集合通信。

模型、优化器及 complete 标记仍采用原文件格式。保存成功后才更新 latest，继续保留 best 和 latest。只允许从本次明确记录的旧代码 hash 恢复；学习率、优化器、数据、种子、日程等配置必须完全匹配。`resume_provenance.json` 记录旧新版本和恢复来源。

32 项 CPU 检查通过，包含模型/梯度一致性、保存后恢复 Adam 历史、配置兼容边界和指定 checkpoint 验证。正式任务前另有 `checkpoint_io_acceptance` 双卡校验：两模型 × 两任务各执行一次保存、破坏内存中的权重和优化器状态、重载后继续更新，并与未中断轨迹比较。

## 队列与归档

09:51 已恢复 `mezo-tasks-queue`。顺序为新增双卡校验 → 中断的普通版 FO → 尚未运行的 SST-2 FO（小学习率优先）→ SQuAD 基线与扫描。队列继续每 180 秒检查两次空闲，不影响 GPU 4 上原有的 MeZO。

09:54 双卡保存、恢复、继续更新校验全部通过，结果见 `gpu_roundtrip.json`。09:57 队列正式启动普通版 FO 1e-5 续训（GPU 2–3）和新学习率 1e-6（GPU 5–6）。续训已成功跨过原中断点，快照记录第 514 步，loss 和梯度有限；其余配置继续排队。`started.json` 保存运行状态与恢复版本信息。

计划第二版为 `../plan_revision2.json`，包含 36 项任务：2 项双卡校验、4 项基线、30 组训练；已有成功任务不会重跑。旧计划和代码、失败状态、CPU 检查及文件验证保存在服务器 `setup/recovery_20261203/`。本目录保存 `plan_before.json`、`amendment.json`、`checkpoint_verified.json` 和检查报告，供追溯版本变化。
