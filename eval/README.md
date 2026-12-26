# B0 单次生成实验

本轮验证两件事。固定输入后能否重放候选选择与成本？仅凭可见测试通过，会高估多少道微型题的修复结果？

## 从仓库根目录复现

使用 Python 3.10+ 和 Git。下面的微型题和重放命令不调用外部模型。Windows 上建议把临时目录设在较短的路径下，避免 Git 路径超长。

~~~bash
python -m pip install -e ".[benchmark]"
python -m pytest -q
python eval/benchmark.py --suite micro
python eval/benchmark.py --replay eval/results/micro
~~~

内置计算器仅用于 [冒烟回归](../tests/test_agent_loop.py)。[微型题](micro.py)中的五个源代码快照各自创建临时 Git 仓库，用文件内容摘要标识基线。每题只向 Agent 提供原始 issue 和源码。B0 使用启发式种子、上游两层和下游一层调用邻域。按文件路径和定义顺序组装代码，超出 4,096 token 的片段整段跳过。关闭模型定位、人工提示与失败反馈。

每题一轮一个候选，编辑协议为完整文件 JSON，生成温度 0.5，最大输出 4,096，每题预算 24,000 tokens。请求前按序列化消息 UTF-8 字节数除以三向上取整，再加最大输出预留额度。实际响应优先使用供应方用量，缺失时估算。超时计入整笔预留，最多重试两次。估算与供应方分词存在偏差，预算不能保证实际账单上限。

## 微型题实测

离线规则替身 `offline-rules-v1` 只接收模型消息，按固定文本变换输出编辑。每次实验先运行[判题器自检](micro_judge.py)。空补丁和错误补丁均应失败，正确补丁应通过，可见测试碰巧通过的补丁应在隐藏检查失败。共 20/20 组自检符合预期。每个预测在新建的原始快照上应用，可见和隐藏检查分别运行。仅在本地执行受控的离线规则编辑，微型题禁用 `--live`。

| 题目 | 可见检查 | 独立判题 | 估算 tokens | 观测 |
|---|---|---|---:|---|
| same-name | 失败 | 失败 | 263 | 同名函数定位到了 accounts，问题涉及 billing |
| cross-file | 通过 | 通过 | 290 | 调用图找到费用计算函数 |
| exception | 通过 | 失败 | 291 | 处理了非法文本，却丢失了缺失值分支 |
| boundary | 通过 | 通过 | 259 | 最低年龄边界与自定义阈值均满足要求 |
| linked | 通过 | 失败 | 265 | 只更新了编码，没有同步更新解码 |
| 合计 | 4/5 | 2/5 | 1,368 | 5 次离线响应，0 次付费调用 |

这组数字用于检验实验流程。样本由项目自建，替身只执行固定规则，无法据此推断大模型或 SWE-bench 的修复率。

## SWE-bench Lite 题单

[固定版 test 数据](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/tree/6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2)有 300 题、12 个仓库。[清单](manifests/lite.json)记录版本、文件 SHA-256 和 55 个实例的基准提交。[划分程序](lite.py)仅投影实例 ID、仓库、基准提交和原始 issue。按题数升序排列仓库，同数按仓库名排序。前 5 个仓库用于试跑，接下来 3 个用于开发，最后 4 个用于留出。组内按实例 ID 升序逐仓库轮取，耗尽后跳过，分别取 5、20、30 题。这个抽样偏向试跑小仓库，三个子集均不代表完整榜单。

~~~bash
python -m eval.lite eval/results/inputs --split pilot
python eval/benchmark.py --suite pilot --data eval/results/inputs/lite.parquet --archives eval/results/inputs
python eval/benchmark.py --replay eval/results/pilot
~~~

首条命令下载固定 Parquet 和对应 GitHub 提交的归档。归档按提交 SHA 命名，核对归档头后只读取普通 Python 文件，排除链接和 Git 历史。预检只做静态定位与 Docker、判题器可用性检查。下表列出本次试跑的静态结果，片段数为预算裁剪后可供模型读取的符号数。

| 实例 | Python 文件 | 片段 | 环境检查 |
|---|---:|---:|---|
| pallets__flask-4045 | 75 | 12 | 缺 Docker |
| mwaskom__seaborn-2848 | 146 | 9 | 缺 Docker |
| pydata__xarray-3364 | 139 | 17 | 缺 Docker |
| astropy__astropy-12907 | 910 | 19 | 缺 Docker |
| psf__requests-1963 | 76 | 18 | 缺 Docker |

5/5 份源码完成静态检查，5/5 个环境异常，已判题 0/5，均保留空预测、零成本和 `resolved=null`。现场无 Docker 和模型密钥，尚未验证官方容器判题、真实模型生成或开发集与留出集的修复率。

### 真实模型与独立判题

在安装了 [SWE-bench 官方评测工具](https://www.swebench.com/SWE-bench/guides/evaluation/) 和 Docker 的隔离评测机上，固定模型版本、评测工具版本和镜像，配置 `LLM_API_KEY`、`LLM_MODEL` 与可选的 `LLM_BASE_URL`。确认费用后显式开启 `--live`。先跑 pilot，确认环境后再分别下载和运行 dev、holdout。留出集仅用于最终比较。

~~~bash
python eval/benchmark.py --suite pilot --data eval/results/inputs/lite.parquet --archives eval/results/inputs --live --output eval/results/live-pilot
~~~

[判题适配器](lite_judge.py)在独立临时目录读取该题完整记录，并用官方 harness 分别运行基线对照和 gold。官方工具跳过空字符串，因此基线对照只增加一个无业务影响的标记文件。对照要求基线失败且 gold 通过。通过后才允许生成，预测提交后再次单独判题。Agent 不执行外部仓库代码，不读参考补丁、判题日志或隐藏测试。预检成功仍需通过实际容器对照才能证明环境可判题。

## 产物和断点

每个输出目录仅供一个写进程使用。以任务、基准提交、策略、配置及实现摘要生成键，按题原子保存 `checkpoints/`。同命令重启跳过已完成题，`--retry-infra` 只重跑环境异常题，可能再次产生模型费用。新配置建议使用新目录保留各次汇总。

- `manifest.json` 保存运行配置、摘要、Python 版本、题单与运行 ID。省略 API 密钥，端点只保留摘要。
- `events.jsonl` 保存检索区间、请求、候选、父候选、验证和退出事件。离线重放根据合格候选的文件数、补丁行数及序号重选，汇总调用成本，校验退出摘要和预测散列。
- `predictions.jsonl` 每题一行，含空补丁。`verdicts.jsonl` 分开保留可见检查、独立结果、环境错误及成本。`controls.json` 保存微型题对照。
- 解决数、失败数、环境异常数分别报告。总分母始终为冻结子集题数，未判题不当作模型失败。发生中断时，重新运行同一命令从完整检查点恢复。

输出可能包含补丁和问题描述片段，默认由 Git 忽略。公开报告仅披露汇总和脱敏的逐题统计。
