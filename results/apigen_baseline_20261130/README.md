# APIGen-60k：原始 Llama 模型基线

2026-11-30。原版 Salesforce 60k，经账号授权从官方固定 revision 下载；任务协议见 [APIGen 说明](../../docs/apigen.md)。尚未进行 APIGen SFT。

## 数据

原始 60,000 条；按工具名唯一性规则排除 260 条（259 条同名但定义不同，1 条定义完全重复）。query 分组后固定划分为 train 58,204 / dev 512 / test 1,024。没有长度过滤损失，未评估 test。

开发集参考答案长度中位数 35、95% 分位数 70、最大 214 tokens；生成预算为 512。输入最大 1,303 tokens。参考答案通过评分回读检查，15 项 CPU 测试通过。

## 评估

使用发布的普通版 Llama-3.2 与固定 4 loops 的循环版，未加载 GSM8K 微调权重。两者相同 prompt，zero-shot、greedy、FP32，TF32 关闭。无约束解码，无答案预填充。主指标要求输出完整合法调用 JSON 且函数名和所有参数匹配；另外从第一段 JSON 提取调用作为格式诊断。评分时忽略调用和对象键顺序。

11 月 30 日 22:54（北京时间）在 hd-4 启动，每个模型四卡按样本分片。普通版于 23:03 完成，循环版于 23:36 完成；所有 worker 和总启动脚本退出码均为 0。23:57 检查时 8 张 GPU 均空闲。

| 指标（512 条 dev） | 普通版 | 循环版，4 loops |
|---|---:|---:|
| 严格完整调用匹配 | 0 / 512 | 0 / 512 |
| 提取 JSON 后调用格式合规 | 26 / 512（5.08%） | 0 / 512 |
| 提取 JSON 后函数名匹配 | 7 / 512（1.37%） | 0 / 512 |
| 提取 JSON 后完整调用匹配 | 4 / 512（0.78%） | 0 / 512 |
| 达到 512-token 上限 | 163 / 512（31.84%） | 258 / 512（50.39%） |
| 平均生成 tokens | 274.33 | 381.46 |

两组严格调用格式合规率也均为 0。原始生成常直接回答问题、复述工具定义，或使用 `tool-call` / `tool Calls` 等字段。循环版在提取首个 JSON 后仍有 380 条根对象字段不符合协议、132 条没有完整 JSON。当前 zero-shot 结果主要暴露输出协议和指令遵循问题；还没有 APIGen SFT 后的成绩。

提取诊断沿用预先固定的 first-JSON 规则，不根据参考答案选择候选，也不将别名字段改成正确字段。该诊断只去掉代码围栏等外层文本，不能视为任意格式下的语义工具调用评测。两个模型均未提供 few-shot 示例、JSON 答案预填充或语法约束解码。

## 记录

- `manifest.json`：固定版本、原始文件 SHA、过滤记录、划分种子和 tokenizer SHA。
- `data_summary.json`：划分、上下文与答案长度统计。
- `final_snapshot.json`：两组完整摘要、配置与代码 SHA、各 worker 统计、退出码和完成时间。
- `dense_summary.json` / `recurrent_summary.json`：最终生成指标；对应 `*_format_audit.json` 为格式诊断。
- `cpu_tests.log`：数据、评分与两个模型的 cached/uncached 生成一致性检查。
- 服务器 study：`/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130`；原始数据、编码数据和逐题输出留在此处。每个模型的最终摘要为 `baseline/{dense,recurrent}/summary.json`。
