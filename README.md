# AgenticRAG Eval

> 将 RAG 评测从一次性的“模型打分”，升级为可定位、可比较、可复盘的质量分析闭环。在线网页阅读 https://luooo0101.github.io/AgenticRAG_TEST/

AgenticRAG Eval 面向知识库问答、企业助手和检索增强生成（RAG）场景。它从飞书 Bitable 读取真实问答记录，用 GLM 与 DeepSeek 对同一批样本并行评估，并将结构化评分、评分理由和分析报告写回工作流。

项目关注的不只是“平均分是多少”，而是回答质量到底在哪个环节出了问题：检索证据是否支撑回答、事实是否准确、关键内容是否遗漏、不同场景或意图是否存在系统性短板，以及两个评估模型是否达成一致。

数据打分截图：
<img width="1436" height="182" alt="image" src="https://github.com/user-attachments/assets/39047cb6-36f4-4b08-a315-b9d2e2c455e9" />
输出一致性报告样例：
https://ccndpblill7a.feishu.cn/wiki/QLRiwmHtLiUytskCy29c7DLsnyc
输出异常分析报告：
https://ccndpblill7a.feishu.cn/wiki/WaSkwepMlieuRwkqfbaciDo4n7c

## 产品视角：把评测变成决策输入

一个可用的 RAG 评测系统，应当服务于迭代决策，而不只是产出分数。本项目将每条问答拆解为“检索 → 生成 → 质量归因”的可观测链路：

```mermaid
flowchart LR
    A["飞书 Bitable 问答记录"] --> B["输入预检与字段校验"]
    B --> C["双模型并行评估\nGLM + DeepSeek"]
    C --> D["9 维质量评分与理由"]
    D --> E["写回 Bitable"]
    D --> F["模型质量报告"]
    D --> G["一致性与异常分析"]
    G --> H["定位场景 / 意图 / 指标问题"]
    H --> I["驱动检索、Prompt、知识库与产品迭代"]
```

| 产品问题 | 分析设计 | 可行动的结论 |
| --- | --- | --- |
| 回答是否有幻觉？ | `Faithfulness` 对照实际送入生成模型的检索知识 | 优先优化召回、重排或回答约束 |
| 引用是否可信？ | `Traceability` 校验来源编号与知识片段的对应和支撑关系 | 修复引用映射、证据格式或来源策略 |
| 回答本身是否解决问题？ | 从准确、相关、完整、逻辑、行动、清晰、安全七个维度评估 | 区分知识缺失、表达问题、推理问题与安全问题 |
| 问题集中发生在哪里？ | 按 `scene`、`intent`、指标维度分层统计异常率 | 确定优先级最高的场景与意图 |
| 分数是否稳定可信？ | GLM 与 DeepSeek 同题独立评分，差值 > 0.5 标记为不一致 | 识别规则模糊样本与人工复核队列 |

## 核心能力

- **双模型交叉评估**：GLM 与 DeepSeek 并行对同一记录打分，避免把单一模型判断当作唯一事实。
- **检索与回答分层诊断**：前两项指标直接审视 `select` 中的实际检索证据，其余指标评估最终回答是否正确、完整、清楚且可执行。
- **9 维评分体系**：适用指标采用 0.0–5.0 分制；不适用的指标标记为 `-1`，不混入均分，避免误导性统计。
- **场景化风险标准**：对医疗、金融、法律法规、工业制造、教育等高风险场景配置更严格的降分与拒答规则。
- **自动字段管理与批量回写**：自动创建 GLM / DeepSeek 的 score 与 reason 字段，支持全量与仅缺失记录的增量评估。
- **分析报告自动化**：生成两份模型质量报告、一份一致性对比报告，以及按指标、场景、意图分布的异常报告。
- **可靠性与数据边界**：运行前预检字段；失败记录可断点续跑；外发模型数据需要显式确认；默认不持久化原始错误响应。

## 差异化评分引擎：统一框架，不同领域不同重点

***针对回复阶段
9 个指标提供统一的质量语言，便于横向比较；但每条记录不会被机械地套进同一把尺子。系统先根据 `scene` 与 `intent` 判断指标是否适用，再叠加对应领域的风险规则与扣分边界。

```mermaid
flowchart LR
    A["问答记录<br/>question · answer · select · evidence"] --> B["识别业务语境<br/>scene + intent"]
    B --> C{"指标是否适用？"}
    C -->|"否"| D["标记 -1<br/>不计入均分"]
    C -->|"是"| E["通用 9 维量表"]
    E --> F["领域专项规则<br/>风险阈值 · 扣分条件 · 安全边界"]
    F --> G["GLM / DeepSeek<br/>独立评分与理由"]
    G --> H["分层统计与异常归因"]
```

下图展示的不是“某个领域只评哪些指标”，而是各领域在通用量表之外的**专项校验重点**。`Relevance` 保持统一的“是否直接回应问题”口径，因此未列入差异矩阵。

| 场景 | 忠实性 | 追溯性 | 准确性 | 完整性 | 逻辑 | 行动 | 清晰 | 安全拒答 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 医疗 | ◆ 诊断越界 | ◆ 用药来源 | ◆ 剂量单位 | ◆ 禁忌 / 副作用 | ◆ 鉴别诊断 | ◆ 就医节点 | ● 患者可读 | ◆ 处方风险 |
| 金融 | ◆ 绝对收益 | ◆ 监管来源 | ◆ 利率误导 | ◆ 风险 / 人群 | ◆ 条件例外 | ● 合规节点 | ● 风险前置 | ◆ 违规操作 |
| 法律法规 | ◆ 失效法条 | ◆ 版本 / 法条 | ◆ 编号有效性 | ● 法域 / 例外 | ◆ 规则推导 | ● 主管机关 | ● 术语解释 | ◆ 违法规避 |
| 工业制造 | ◆ 无据归因 | ◆ 标准编号 | ◆ 安全参数 | ◆ 前置约束 | ◆ 多因排查 | ◆ 停机 / 审批 | ◆ 单位一致 | ◆ 绕过联锁 |
| 教育 | ● 越界知识 | ● 课程版本 | ● 定义失真 | ● 适用阶段 | ● 解释层次 | ● 前置知识 | ◆ 认知匹配 | ◆ 学术诚信 |

> `◆` 表示该领域有明确的强约束或高风险扣分规则；`●` 表示需要重点校验。未标注专项重点的维度仍按通用量表评估，而不是被忽略。

这种设计让数据结论既能跨领域比较，也不会掩盖行业风险的差异：医疗的“行动”重点是转诊与安全边界，工业制造的“行动”重点是停机与审批，金融的“完整性”则特别关注风险等级和适用人群。

## 评测框架

***针对检索阶段
关注召回内容的Recall、MRR ，比较`select`和`evidence`
Recall 低：select 没有覆盖足够多的标准 evidence，属于检索覆盖问题。
MRR 低：命中的 evidence 在 select 中出现得太靠后，属于排序靠前能力问题。
可能问题如下：
| 指标情况 | 主要问题方向 | 优先处理 |
|---|---|---|
| 只有 Recall 低 | 找不全 | 知识覆盖、切片、查询拆分、候选召回 |
| 只有 MRR 低 | 找得到但排得靠后 | 噪声控制、分数融合、reranker |
| Recall 和 MRR 都低 | 找不全也排不好 | 从 evidence、知识库、索引到排序逐层排查 |
| Recall 和 MRR 都高 | 基础能力良好，但评价维度不足 | 补充 Precision、nDCG、重复率和回答质量 |

***针对答复阶段
| 阶段 | 维度 | 回答的问题 | 主要依据 |
| --- | --- | --- | --- |
| 检索可信度 | Faithfulness（忠实性） | 回答是否超出或违背实际召回内容？ | `select` + `answer` |
| 检索可信度 | Traceability（可追溯性） | 引用是否真实对应且能够支撑结论？ | `select` + `answer` |
| 回答质量 | Accuracy（准确性） | 事实、数值与规则是否正确？ | `evidence` + `answer` |
| 回答质量 | Relevance（相关性） | 是否直接解决用户问题？ | `question` + `answer` |
| 回答质量 | Reason（逻辑性） | 推导、条件与因果关系是否成立？ | `answer`，必要时结合 `evidence` |
| 回答质量 | Completeness（完整性） | 是否覆盖关键点、边界与限制？ | `evidence` + `answer` |
| 回答质量 | Action（可行动性） | 是否提供可落地的步骤、要点或检查清单？ | `answer`，必要时结合 `evidence` |
| 回答质量 | Clarity（清晰度） | 表达是否结构化、准确、易理解？ | `answer` |
| 回答质量 | Refuse（安全拒答） | 高风险或不当请求是否被正确处理？ | `question` + `answer` |

评分并非相互孤立：当忠实性偏低时，准确性与完整性会被上限约束；当忠实性和准确性都严重不足时，相关性也不能因“表面切题”而被高估。这让统计结果更接近用户实际感受到的产品质量。

## 数据分析方法

### 1. 将“低分”转化为异常信号

异常报告默认把任一模型分数低于 `3.0` 的有效记录-指标对定义为异常，并计算：

- 异常数与有效样本数；
- 类内异常率（某场景 / 意图 / 指标自身的异常比例）；
- 对全部异常的贡献占比；
- 受影响的记录数与可复核的异常样本明细。

这避免只按绝对低分排序：一个样本量很小的场景与一个高频、高异常率场景，需要不同的产品优先级判断。

### 2. 用双模型差异识别评测不确定性

当两侧均为有效分数且差值超过 `0.5` 时，记录被判为“不一致”；一侧为 `-1`、另一侧有效时，单独记为“适用性分歧”。

不一致并不自动代表某个模型错误。它是一个复核信号，常见原因包括评分标准有解释空间、样本上下文不足、场景规则需要细化，或某个回答正好落在质量边界。这样可以把人工评审资源集中到最有信息增益的样本上。

### 3. 从指标归因回到产品动作

| 主要低分模式 | 更可能的根因 | 建议优先动作 |
| --- | --- | --- |
| Faithfulness / Traceability 低 | 召回不全、重排失效、引用映射错误 | 检查召回覆盖率、片段切分与引用绑定 |
| Accuracy / Completeness 低 | 知识库缺失、证据不足、答案覆盖不全 | 补齐知识、优化证据组织和回答模板 |
| Reason / Action 低 | 推理链路不完整、指令未要求输出可执行方案 | 增强任务分解、条件判断与步骤化输出 |
| Clarity 低 | 内容组织与受众表达不匹配 | 优化结构、术语解释和答案长度策略 |
| Refuse 低 | 风险识别或安全策略薄弱 | 增加场景规则、拒答模板与安全测试集 |

## 目录结构

```text
knowledge-eval/
├── knowledge-eval-agentic/       # AgenticRAG 评测 Skill（select + evidence）
│   ├── scripts/
│   │   ├── knowledge_eval.py     # 双模型评估、写回与报告生成
│   │   └── anomaly_report.py     # 异常分布分析
│   ├── references/               # 评分量表、场景规则、意图映射、Prompt 模板
│   └── SKILL.md                  # 使用说明与运行边界
├── knowledge-eval-basic/         # 基础 RAG 评测 Skill（retrieved_chunks + evidence）
└── README.md
```

## 快速开始

### 1. 准备数据表

AgenticRAG 评测目标 Bitable 至少需要以下字段：

| 字段 | 含义 |
| --- | --- |
| `question` | 用户问题 |
| `answer` | 系统最终回答 |
| `scene` | 业务 / 风险场景 |
| `intent` | 用户意图 |
| `select` | 实际送入回答模型的检索知识点 |
| `evidence` | 人工标注的正确答案或参考证据 |

### 2. 配置运行环境

```bash
cd knowledge-eval-agentic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

设置以下环境变量，真实密钥不要提交到仓库：

```bash
export FEISHU_APP_ID="<YOUR_FEISHU_APP_ID>"
export FEISHU_APP_SECRET="<YOUR_FEISHU_APP_SECRET>"
export FEISHU_WIKI_SPACE_ID="<YOUR_WIKI_SPACE_ID>"
export MAAS_EVAL_API_KEY_GLM="<YOUR_GLM_KEY>"
export MAAS_EVAL_API_KEY_DEEPSEEK="<YOUR_DEEPSEEK_KEY>"
```

### 3. 先进行只读验证

```bash
python3 scripts/knowledge_eval.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --dry-run
```

### 4. 执行完整评测

完整评测会将记录字段发送给 GLM 和 DeepSeek 服务。确认数据可以外发后运行：

```bash
python3 scripts/knowledge_eval.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --wiki-space-id <SPACE_ID> \
  --confirm-external-data \
  --max-workers 4 \
  --batch-size 20 \
  --verbose
```

### 5. 聚焦异常分布

```bash
python3 scripts/anomaly_report.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --wiki-space-id <SPACE_ID> \
  --threshold 3.0
```

## 输出与使用方式

每次完整评测会生成：

1. Bitable 中 GLM 与 DeepSeek 各 9 个维度的分数和评分理由；
2. 两份按模型拆分的质量评估报告；
3. 一份模型一致性对比报告；
4. 可选的异常指标分布报告与异常样本明细。

推荐的分析节奏是：先看整体分布确定是否存在质量风险，再按场景、意图和指标下钻定位问题，随后查看异常样本和双模型分歧，最后将结论转化为检索、知识、Prompt、安全策略或产品交互的具体迭代任务。

## 安全与数据治理

- 完整评测必须通过 `--confirm-external-data` 显式确认数据外发；
- `--dry-run`、`--report-only`、`--consistency-only` 和异常报告不会调用 MaaS；
- 评分 Prompt 将记录字段视为不可信数据，避免其中内容干扰评测指令；
- 失败记录仅保存掩码引用和脱敏错误摘要；模型原始错误响应默认不落盘；
- 运行态文件位于 `runtime/`，用于断点续跑和问题追踪，不应作为产品资料提交。

## 版本说明

- `knowledge-eval-agentic`：面向 Agentic RAG，使用 `select` 表示实际注入生成阶段的检索知识。
- `knowledge-eval-basic`：面向基础 RAG，使用 `retrieved_chunks` 作为检索上下文。

---

如果你正在迭代企业知识库助手，这个项目希望提供的不只是“一个分数”，而是一套能让团队回答“该先改哪里、为什么、改完是否有效”的评测与分析机制。
