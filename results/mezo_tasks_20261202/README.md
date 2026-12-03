# MeZO 原文任务启动记录

最新：[12 月 3 日 19:19 完整结果](update_20261203_1919.md)：SST-2 全部完成，SQuAD 正在推进，队列正常。

已补 [FO 网格与断点恢复](recovery_20261203/README.md)，使用第二版计划。

最新：[12 月 3 日结果与队列异常](update_20261203_0943.md)。下文为首次启动记录。

使用现有普通版 Llama 和固定 4 loops 循环版，先 SST-2、后 SQuAD，对比 Full FO 与 MeZO。详细配置见 [实验协议](../../docs/mezo_tasks.md)。

2026-12-02 22:24：数据已准备，27 项 CPU 检查通过，hd-4 的 tmux 等待队列已启动。8 张 GPU 均被占用，尚无 GPU 校验、训练或基线结果。

本目录保存固定 `plan.json`、CPU 检查报告及日志、启动时 `queue_status.json`。实时状态以服务器 study 目录为准。训练和生成明细、checkpoint 留在服务器大盘。
