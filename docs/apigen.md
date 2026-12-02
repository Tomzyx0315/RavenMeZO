# APIGen 原始模型基线

2026-11-30。用户选择 **Salesforce 原版 APIGen-60k**，已完成账号授权并下载固定版本。本轮先做数据准备和两个原始模型的评估。

## 数据与模型

- 数据：`Salesforce/xlam-function-calling-60k`，固定 revision `26d14ebfe18b1f7b524bd39b404b50af5dc97866`，文件 `xlam_function_calling_60k.json`。[官方数据卡](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)。
- 模型：现有 Llama-3.2 普通版和固定 4 loops 循环版的发布 checkpoint，版本同 `llama_pair/sources.json`。不加载 GSM8K 微调权重。
- 同一 tokenizer、同一纯文本 completion prompt、zero-shot，无示范答案或 JSON 预填充；训练数据准备仅监督目标调用 JSON 和 EOS。
- 按规范化后的 query 分组，固定 seed 20261130，依次分出至少 512 条 dev、1,024 条 test，其余为 train。相同 query 不跨 split；工具库可以共享，因此是任务分布内评估，不宣称未见工具泛化。
- 先划分，再按 2,048-token 训练长度过滤，完整保留答案；dev/test 保留所有分配到的样本。最终 train/dev/test 为 58,204 / 512 / 1,024，均无超长样本。原始 60,000 条中排除 260 条工具名重复的记录（259 条同名但定义不同，1 条定义完全重复），ID 和原因在 manifest 中保存。

## 评估约定

先评估全部 dev，test 留到后续选定方案后使用。Greedy、最多 512 个新 token、FP32、TF32 关闭。循环版 s0 使用 state seed 98412 和 example ID，按完整 prompt + 生成预算分配一次，cache/uncached 共享该状态。超出模型 context 直接报错，不静默截断。

输出格式为 `{"tool_calls":[{"name":"...","arguments":{...}}]}`。遇 EOS 或从回答开头形成完整 JSON（或闭合 JSON 代码围栏）停止；没有语法约束解码，不读取参考答案决定停止。

主要指标是严格格式下的 **完整调用匹配率**：函数名和所有参数值都与参考一致，忽略调用顺序及 JSON 字典键顺序，保留重复调用数量、参数数组顺序和字符串内容。额外参数也算不匹配。这是参考答案匹配，不是执行等价性或 BFCL 官方分数。

同时报告 JSON 可解析率、调用格式合规率、函数名匹配率、保留调用顺序的匹配率，以及单调用/多调用/空调用分组成绩。另报从输出中提取第一个完整 JSON 后的匹配率，仅诊断格式问题，不替代主指标；提取过程不看参考答案。原始输出逐题保存。

## 位置与执行

代码/环境仍在 `/data/zhangyuxuan/RavenMeZO`；原始数据、编码数据、生成结果和日志全部位于 `/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130/`。

用户于 11 月 30 日完成官方账号授权。本机从官方固定 revision 下载后传至 hd-4；两端 SHA-256 一致：`4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`。原始文件 96,116,570 bytes；Mac 临时数据副本已在核验后删除。账号凭证未传到服务器或镜像。

```bash
# 在能够连接官方 Hugging Face 且已登录的环境运行，output 指向数据目录。
python -m llama_pair.apigen.download --output /path/to/apigen/raw

# hd-4；如果从别处下载，先将原始文件传到此 study/raw 目录。
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
python -m llama_pair.apigen.prepare \
  --raw "$RAVEN_STORAGE/studies/apigen_20261130/raw/xlam_function_calling_60k.json" \
  --model-root "$RAVEN_STORAGE/llama32_pair_20261129/models" \
  --output "$RAVEN_STORAGE/studies/apigen_20261130/data"

# 先按现有规则检查 GPU 空闲，再在 tmux 中运行。每个模型可独立评估。
bash scripts/hd4_apigen_baseline_one.sh dense GPU_INDEX
bash scripts/hd4_apigen_baseline_one.sh recurrent GPU_INDEX
```

如使用多卡，将同一模型的 rank/world-size 作为脚本第三、四参数传入，每个进程一张已分配卡；全部完成后用 `python -m llama_pair.apigen.evaluate --collect OUTPUT_DIR` 汇总。一次启动八个评估 worker 可用 `bash scripts/hd4_apigen_baseline_all.sh 0 1 2 3 4 5 6 7`，前四卡 dense、后四卡 recurrent；脚本检查 GPU 空闲、用文件锁防止重复启动，并在结束后汇总。此脚本应在 tmux 中运行。

## 准备状态

11 月 30 日：代码及启动脚本已同步到 hd-4，15 项 CPU 检查全部通过（6.82 秒），包括参考调用评分、query 分组、监督标签移位，以及两个模型的 cached/uncached 生成一致性。日志为 study 目录下 `setup/cpu_tests.log`。全部有效记录的参考答案均通过评分回读检查。开发集答案长度中位数 35、95% 分位数 70、最长 214 tokens，均在生成预算内。

11 月 30 日 22:54（北京时间），在 hd-4 的 `raven-apigen-baseline` tmux 会话启动 512 条 dev 的两个原始模型评估，各用四张卡进行独立样本分片；于当日 23:36 全部完成。严格完整调用匹配两组均为 0/512；提取 JSON 后普通版 4/512、循环版 0/512。后续已于 12 月 1 日启动 [FO-Adam / MeZO-SGD 学习率扫描](apigen_sweep.md)。本页的原始模型结果记录在 [基线结果目录](../results/apigen_baseline_20261130/README.md)。

## 数据版本区别

公开的 Argilla 合集由原版 60k 与 49,402 条 Synth-APIGen 合并；SmolTalk 的 `apigen-80k` 从这个合集取样。新增数据来自合成 Python 函数并包含不适用工具的样本，不能视为原版的等价下载副本。[合集说明](https://huggingface.co/datasets/argilla/apigen-function-calling)、[SmolTalk 配比说明](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/blob/492f43bb75cfc708660a9055b6eabeced4949c72/README.md)。
