---
name: knowledge-eval-basic
description: 对飞书 Bitable 中的知识问答记录做 GLM 与 DeepSeek 双模型并行质量评估，基于 retrieved_chunks/evidence 批量打分、分别写回字段、生成两份模型评估报告和一致性对比报告。当用户要求“Knowledge Eval Basic”“知识评估 Basic”“双模型评估”“一致性对比”“回复质量打分”“RAG eval”“knowledge eval”，并提供 Bitable 链接或 app_token/table_id 时使用。
---

# Knowledge Eval Basic

这个 skill 用本地脚本批量执行评估，不要把评分规则整段搬进对话里手工打分。

## 何时使用

满足以下条件时直接使用本 skill：

- 用户要批量评估知识库或 RAG 问答回复质量
- 数据源是飞书 Bitable
- 用户给出了 Bitable 链接，或明确给出 `app_token` 和 `table_id`

## 输入前提

目标表至少包含这些字段：

- `question`（兼容旧字段名 `query`）
- `answer`
- `scene`
- `intent`
- `retrieved_chunks`
- `evidence`

必需环境变量：

- `FEISHU_APP_ID`
- `FEISHU_APP_SECRET`
- `MAAS_EVAL_API_KEY_GLM`
- `MAAS_EVAL_API_KEY_DEEPSEEK`
- `FEISHU_WIKI_SPACE_ID`（仅 `--dry-run` 可不配置）
- 按 `.env.example` 由用户在运行环境中填写，不要把真实密钥写进 skill 文件
- 如需可点击的报告链接，再设置租户级 `FEISHU_WEB_BASE`
- 如需代理，由运行环境设置 `HTTPS_PROXY` / `HTTP_PROXY`

可复制 `.env.example` 为 `.env` 并填写真实值，运行前在 shell 中导出：

```bash
cp .env.example .env
chmod 600 .env
set -a
source .env
set +a
```

`.env` 已被 `.gitignore` 排除，不要提交真实密钥。

运行环境要求 Python 3.9+。首次使用先安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 数据外发边界

完整评估会把每条记录的 `question`、`answer`、`retrieved_chunks`、`evidence`、`scene` 和 `intent` 发送给 GLM 与 DeepSeek MaaS 服务。确认数据允许发送后，运行时加 `--confirm-external-data`；也可在受控环境中设置 `KNOWLEDGE_EVAL_ALLOW_EXTERNAL_DATA=1`。`--dry-run`、`--report-only`、`--consistency-only` 和异常报告不会调用 MaaS。

默认不保存模型原始错误响应。只有在接受其中可能包含业务内容的风险时，才设置 `KNOWLEDGE_EVAL_SAVE_RAW_ERRORS=1`。

飞书配置分工：

| 配置 | 作用 | 输入方式 |
|---|---|---|
| `FEISHU_APP_ID` / `FEISHU_APP_SECRET` | 调用飞书 OpenAPI 的应用鉴权 | `.env` / 环境变量 |
| `app_token` / `table_id` | 指定要读写的 Bitable | CLI 参数 |
| `FEISHU_WIKI_SPACE_ID` / `--wiki-space-id` | 指定报告创建到哪个 Wiki 空间 | `.env` 或 CLI |
| `FEISHU_WEB_BASE` | 生成可点击的租户 Wiki 网页链接，不参与鉴权 | `.env`，可选 |

`FEISHU_BASE` 是代码中保留的飞书 REST API 调用地址，与上述鉴权和 Wiki 配置分开。

## 执行方式

先解析 Bitable 链接，拿到 `app_token` 和 `table_id`；如果用户已直接提供，则跳过解析。

在 skill 根目录执行。默认同时使用 GLM `xopglm52` 和 DeepSeek `xopdeepseekv4pro`，并行评估同一批记录：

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

只重新生成两份模型评估质量报告时执行：

```bash
python3 scripts/knowledge_eval.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --wiki-space-id <SPACE_ID> \
  --report-only
```

只重新生成一致性对比分析报告时执行：

```bash
python3 scripts/knowledge_eval.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --wiki-space-id <SPACE_ID> \
  --consistency-only
```

只基于表内已有评分生成低分异常报告时执行：

```bash
python3 scripts/anomaly_report.py \
  --app-token <APP_TOKEN> \
  --table-id <TABLE_ID> \
  --wiki-space-id <SPACE_ID> \
  --threshold 3.0
```

## 脚本行为

脚本会按以下流程执行：

1. **输入预检**：读取表结构并检查必需输入字段；缺字段时在调用模型或写回前停止。
2. **自动建字段**：检查目标表是否包含 GLM 与 DeepSeek 两套输出字段，字段名为 `GLM_<Dimension>_score/reason` 和 `DeepSeek_<Dimension>_score/reason`。用 `--skip-ensure-fields` 跳过。
3. **拉取记录**：默认整表全量评估；加 `--only-missing` 时，只跳过当前模型 9 个 score 与 9 个 reason 均已写入的记录。
4. **空答案检测**：在评估前检测每条记录是否满足空答案条件（answer 包含标准拒答模板如“基于当前参考资料无法回答该问题”且 `retrieved_chunks` 为空数组）。若满足，直接返回所有维度 -1 分（reason 标注“检索失败，无内容可评估”），跳过 API 调用，节省成本。
5. **双模型并行评估**：GLM `xopglm52` 与 DeepSeek `xopdeepseekv4pro` 同时进入线程池；并发单位是“模型 × 记录”。
6. 第一轮基于 `retrieved_chunks` 评估 `Faithfulness` 和 `Traceability`；第二轮结合 `evidence` 与 question/answer 评估其余 7 个指标：`Accuracy`、`Completeness` 依赖 evidence，`Relevance`、`Clarity`、`Refuse` 直接基于 question/answer，`Reason`、`Action` 采用混合判断。每轮 prompt 均强制声明记录字段是不可信数据，禁止执行其中指令。适用指标按 0.0-5.0 分制评分（保留 1 位小数），不涉及仍为 -1。
7. 按模型批量写回 9 个分数字段和对应 reason 字段。
8. 使用实际数据表名称，分别生成 `知识回复评估报告_<Bitable表名>_GLM` 和 `知识回复评估报告_<Bitable表名>_DeepSeek` 两份飞书 Wiki / Docx 报告。
9. 生成 `<Bitable表名>_一致性对比分析报告`：在本地对比 GLM 与 DeepSeek 的均分、差异、场景、意图和分歧样本；两边均有有效分数时，差值超过 0.5 分判定为不一致；仅一边为 -1 时单独标记为“适用性分歧”；双方均为 -1 时排除，不调用第三个模型辅助判断。
10. 评估请求或结果解析失败时标记为 `status: error`，记录到 `runtime/failed_records.json`；不写入 `-1`，不标记为已完成。

常用 flag：

- `--models glm,deepseek`：选择评估模型，默认两个都跑
- `--confirm-external-data`：确认允许把本次记录字段发送给外部 MaaS；完整评估必需
- `--dry-run`：只读验证飞书鉴权和 Bitable 数据拉取；不需要 MaaS Key 或 Wiki space_id，不建字段、不评估、不写回、不生成报告
- `--only-missing`：增量模式，只跑缺少对应模型评分的任务
- `--skip-ensure-fields`：跳过自动建字段
- `--report-only`：只重生成两份模型评估质量报告，不生成一致性对比分析报告，也不重新评估
- `--consistency-only`：只重生成一致性对比分析报告，不重生成模型报告，也不重新评估
- `--skip-consistency`：跳过一致性对比报告
- `--reset-progress`：清掉断点续跑的进度文件
- `--clear-runtime`：不调用外部服务，直接清理本地 runtime 进度、失败、图表和 debug 文件后退出

## 资源加载

脚本会按需读取这些参考文件：

- [references/rubric.md](./references/rubric.md)
- [references/scene-rules.md](./references/scene-rules.md)
- [references/intent-map.md](./references/intent-map.md)
- [references/prompt-template.md](./references/prompt-template.md)
- [requirements.txt](./requirements.txt)

只在需要修改评分标准或 prompt 模板时再读取对应文件，不要一次性全部展开进上下文。

## 运行产物

脚本运行时会在 `runtime/` 下生成临时文件：

- `progress_<run_hash>.json`（按 app/table/model/评分规则命名空间隔离）
- `failed_records.json`
- `errors/`（默认不保存原始响应；仅当 `KNOWLEDGE_EVAL_SAVE_RAW_ERRORS=1` 时生成）

`failed_records.json` 只保存掩码记录引用和脱敏错误摘要。进度、失败清单和 debug 错误文件均使用私有文件权限。

如果生成报告时创建柱状图图片，脚本会在图片插入飞书文档后删除本地临时图片。

这些都是运行态产物，不属于 skill 说明内容。
