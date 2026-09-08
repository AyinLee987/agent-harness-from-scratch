# 医疗 RAG 语料维护

本地运行库是 `data/rag.sqlite`。`data/` 和 `.env` 被 Git 忽略；复制代码并不会自动带走已经导入的语料、向量缓存或密钥。

## 2026-09-07 导入验收

正式入库新增 1,016 篇 MedlinePlus 英文主题摘要，加上原有 12 篇中文整理文档，共 **1,028 篇 ACTIVE 文档**，稳定 logical_id 也为 1,028 个。全部使用 `medical-parent-child-v2`；有效父块 3,283，实际可检索子块 3,863（共 7,146 块）。原版本保留为 SUPERSEDED，不计入有效文档数。

新增英文主题中的 1 个空摘要排除；新增 1,016 篇入库失败数为 0。所有有效块的结构/源位置校验错误和超长警告均为 0。新增语料最大 contextual_text 为 1,741 字符，当前重排序上限 2,000 覆盖这批全部完整子块。

相关 134 项离线测试通过。实际 warm startup 在明确禁止文档 embedding API 调用的条件下约 2.12 秒完成整库加载，验证文档向量从缓存复用；该时间仅是本机一次测量，不是服务时延保证。

真实模型检索冒烟测试共 7 条（6 条中文、1 条英文）：带状疱疹、偏头痛、肾结石、GERD、乳糖不耐受、A1C 和心脏手术表格问题，均在首位命中预期主题，`degraded_components` 均为空。单次检索约 3.02–5.45 秒。输入在 `tests/fixtures/rag_medical_smoke.json`，不由常规 pytest 自动触发付费调用。这只是少量正例冒烟测试，不是临床准确率或全库召回率评估；默认相关性门槛仍可能保留低分候选，证据门控和临床验收仍需独立评估。

原 ZIP、逐篇 Markdown、导入清单 `manifest.json` 和实际检索验收 `validation-report.json` 位于 `data/medical_corpus/medlineplus-2026-09-05/`。导入前原库备份位于 `data/rag.before-medlineplus-2026-09-07.sqlite`，没有删除原有文档。

## 来源与边界

本次扩充使用 [MedlinePlus 官方 XML 数据集](https://medlineplus.gov/xml.html) 的 2026-09-05 快照，仅导入英文健康主题的非空 `full-summary`。这些是健康科普摘要，不是完整诊疗指南，也不是所有药物的完整说明书。保留原文，不由模型批量翻译医学事实。

[官方内容使用说明](https://medlineplus.gov/about/using/usingcontent/)将健康主题摘要列为可再利用的公有领域内容，并要求注明来源。每篇保留 `Source: MedlinePlus, National Library of Medicine.` 和原始 URL。不抓取 `site` 外链、A.D.A.M. 百科、ASHP 药品专论、图片或第三方网页正文。

稳定主题 ID 用作 `logical_id`，快照日期用作 `version`。XML 的生成日期不是医学复核日期，`date-created` 也不能冒充最近更新日期。资料标记 `language=en`、`jurisdiction=US`、`document_type=health_topic`、`summary_only=true`、`review_required=true`。回答模型能看到地区、语言、资料类型和复核标记；检索命中或 `sufficient` 状态不意味着经过临床验收。

原有 12 篇中文整理文档仍在 `data/rag_sources/curated-2026-09-07/`。批量原文、Markdown 和清单保存在 `data/medical_corpus/`，不放入启动自动扫描目录，避免文件名和默认地区覆盖正式来源元数据。

## 导入与复用

在项目根目录执行（使用项目已安装依赖的 Python）：

```powershell
python -m app.medical_corpus --snapshot 2026-09-05 --prepare-only
python -m app.medical_corpus --snapshot 2026-09-05
```

运行 `python -m app.medical_corpus --help` 查看离线 ZIP、输出目录、数量上限和数据库选项。同一快照重跑会跳过已生效的相同版本；失败的文档不会替换旧的生效版本。未来快照需确认下载页实际提供该日期，不能假定历史包永久在线。

`.env` 当前相关设置：

```dotenv
ENABLE_RAG=1
ENABLE_LLM_RERANKER=1
RAG_RERANK_MAX_PASSAGE_CHARS=2000
RAG_DB_PATH=data/rag.sqlite
RAG_SOURCE_DIR=data/rag_sources
RAG_EMBEDDING_BATCH_SIZE=20
RAG_EMBEDDING_CACHE_DB_PATH=data/rag_embeddings.sqlite
```

LLM 重排序使用 `models.fast`；若其 provider 为 `auto`，继承主模型。每次检索额外调用一次模型，增加延迟和费用；如果模型失败，管道会在 `degraded_components` 标记 `reranker` 并回退 RRF 顺序。上面的开关需要后端进程重新启动才生效。

文档向量按端点、模型和完整 `contextual_text` 隔离缓存。缓存文件不保存 API 密钥，但向量仍属于语料派生数据。首次导入需要向量 API；后续启动复用磁盘缓存，在内存重建搜索索引，不再重复请求未变化的文档向量。查询向量和 LLM 重排序仍调用外部模型。更换端点/模型/分块正文会产生新缓存，不能视作免费操作。

## Markdown 分块 v2

已修复同级标题错误嵌套、普通编号列表误当标题、空行/拼接导致引用偏移不匹配，以及普通无标点长段缺少边界的问题。ATX/Setext 标题、围栏代码和有效 Markdown 表格都有专门处理。

下载转换阶段也保留 HTML 表格的列关系：13 篇中的 17 张原表包含 1 张空表，其余 16 张转成 19 个 Markdown 分组表，81 个数据行全部保留，单元格内的多项治疗仍在同一行。可明确识别的跨列分组标题保留；复杂 rowspan/colspan、列数不一致或嵌套表格会拒绝该主题并报告，不能静默摊平成含义不明的段落。

`char_start/char_end` 指向 `normalized_content`，不是未经规范化的原始字节位置。普通块文本必须严格等于该范围；表格“表头 + 当前行”属于非连续重组，使用 `metadata.source_spans` 精确描述来源，不能假定整个包围范围就是块正文。

含剂量、禁忌、警告的完整段落和表格行可以超过目标长度，并产生校验警告，以免为满足长度而拆散临床条件。长度是启发式 token 估计，不是模型 tokenizer 的精确计数。这不是完整 CommonMark 解析器，也不能保证识别任意文档中的所有医学依赖；复杂 PDF、跨页表格和人工审核仍需另外处理。
