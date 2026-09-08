# 多模态解析与入库框架

本阶段是可运行的解析/入库基础层，不是完整的文件上传管理系统。聊天 ReAct
循环和原有文本入库接口保持独立；没有自动把用户聊天附件写入公共知识库。

## 已实现的边界

- TXT/Markdown：本地 UTF-8 解析，保留文字，不进行有损解码。
- PDF：本地 pypdf 提取文本层，逐页保存真实页码；不调用图片 API、不做 OCR。
- 图片/音频：可替换 DocumentParser 接口及项目约定的 http_json 适配器。
  尚未选择具体服务商，配置默认关闭，BASE_URL/API_KEY 留空。
- SourceAsset → ParsedDocument/ContentBlock → 原有父子 chunk 的来源映射。
  原件单独保存，SQLite 的 raw_content 仍是提取文本，不塞二进制或 base64。
- 解析预览与发布分开；PDF、图片、音频必须显式确认审核，空结果不能发布。
- 原件页码、资产 ID、解析方式进入 RAG 流程卡片。生成型图片说明有额外提示，
  不作为直接原文冒充已核实医学事实。

尚未实现：浏览器文件上传、持久化解析任务队列、人工审核管理页、扫描 PDF OCR
自动衔接、原件预览/区域高亮、视频解析、原生图片向量检索、多租户权限系统。
SourceRegion 的 bbox 是扩展占位；当前不解释服务商的坐标系或据此绘制高亮。

## 安装与配置

在现有项目环境安装可选依赖：

```powershell
python -m pip install -r requirements-parsing.txt
```

PDF 不需要 base_url 或 api_key。pypdf 的依赖是惰性导入，不装该依赖不会阻止
原有聊天或 TXT/Markdown 路径运行。

本地 .env 和受版本控制的 .env.example 都包含以下设置，真实密钥只填本地 .env：

```dotenv
RAG_PDF_PARSER=pypdf
RAG_PARSING_ASSET_DIR=data/rag_assets
RAG_ALLOW_REMOTE_PARSING=0

RAG_IMAGE_PARSER_PROVIDER=disabled
RAG_IMAGE_PARSER_BASE_URL=
RAG_IMAGE_PARSER_API_KEY=
RAG_IMAGE_PARSER_ENDPOINT=/parse
RAG_IMAGE_PARSER_MODEL=

RAG_AUDIO_PARSER_PROVIDER=disabled
RAG_AUDIO_PARSER_BASE_URL=
RAG_AUDIO_PARSER_API_KEY=
RAG_AUDIO_PARSER_ENDPOINT=/parse
RAG_AUDIO_PARSER_MODEL=
```

启用某一类外部解析时，同时设置它的 PROVIDER=http_json 和
RAG_ALLOW_REMOTE_PARSING=1，再填服务地址。ENDPOINT 追加在 BASE_URL 后面，
例如 https://parser.example/v1 加 /parse 得到 https://parser.example/v1/parse。
MODEL 可选，API_KEY 不继承聊天或 embedding 密钥；自建无鉴权本机服务可留空。
除 loopback 本机地址外只允许 HTTPS；不跟随重定向、不使用环境代理、不自动重试。

**http_json 是本项目定义的接口契约，不是所有 OCR/ASR 服务通用的协议。**
不能直接假定视觉聊天 API、音频转写 API 或某家 OCR API 只改地址就能兼容。
选定服务商后新增适配器，不必修改知识库和切块层。

## 先解析，再审核发布

```powershell
python -m app.rag_parse "C:\documents\guide.pdf"
```

该命令只解析并保存原件及结构化 JSON，不构造 embedding provider、不修改 RAG
数据库。PDF 解析完全本地；显式启用的图片/音频解析会把文件内容交给配置的服务。
远程请求使用 source.bin 作为上传文件名，但这不会移除文件内容本身的患者信息。

输出包括 parser、block_count、requires_review、warnings、parsed_json。
检查 parsed_json 对应内容与原件，尤其药名、剂量、单位、小数点、否定词和表格关系。
确认后复用这份结果入库，不重复调用 OCR/ASR：

```powershell
python -m app.rag_parse "data\rag_assets\<sha256>\parsed-<fingerprint>.json" --from-parsed --publish --reviewed --logical-id "manual/guide" --title "资料标题" --publisher "实际发布机构" --language zh-CN --jurisdiction CN --version 1
```

--publish 会使用现有 RAG embedding 配置，可能产生外部调用与费用；只有解析不产生
embedding 调用。--reviewed 是操作者确认，不是系统自动完成专业医学审查。
源文件按 SHA-256 保存，相同字节复用原件。解析器版本、配置指纹、正文和来源位置
参与发布去重；API key 轮换不改变解析配置指纹，密钥和原始服务 URL 不写入解析结果。
失败发布不替换旧 ACTIVE 文档，原件/解析结果保留供排查，不自动删除。

**CLI 是独立进程。** 发布会写入 SQLite 和向量缓存，但不会刷新其他正在运行的
服务进程的内存索引；需要重新启动 RAG 服务加载新版本。未来上传接口应调用同进程
入库协调器或增加索引版本通知，不能把“写库成功”当成“所有进程已可检索”。

## 图片/音频 http_json 契约

请求：multipart POST，file 字段为原始文件，MODEL 非空时另带 model 字段；
API_KEY 非空时使用 Authorization: Bearer。响应必须为未压缩 JSON，示例音频结果：

```json
{
  "parser_version": "asr-service-v1",
  "blocks": [
    {
      "text": "用于测试的转写正文。",
      "block_type": "transcript",
      "extraction_method": "asr",
      "source_regions": [{"start_seconds": 0.0, "end_seconds": 3.2}]
    }
  ],
  "warnings": []
}
```

图片 OCR 可用 block_type=paragraph、extraction_method=ocr；模型生成图像描述须
标为 image_model_description，不能伪称直接抽取。适配器始终强制 requires_review，
图片缺少 extraction_method 时标为 image_unverified，不默认猜成 OCR。
不接受服务返回的原件身份、存储路径、审核通过声明或任意 metadata。

解析器可通过构造注入替换，AssetStore 同时提供本地文件和内存实现；测试使用
假解析器、httpx MockTransport 与内存知识库，不依赖外部服务。

## PDF 限制与资源边界

pypdf 适合有文本层的 PDF，不是 OCR 引擎。空页/扫描页可能无文字，含图页也可能
只提取到周边正文，均保留警告；混合 PDF 不会偷偷上传缺失页面。表格阅读顺序、
跨页关系、公式和隐藏 OCR 错误不能仅凭提取结果验证，所有 PDF 默认要求审核。
参考：[pypdf 官方提取说明](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)。

默认限制：文件 20 MiB、200 页、2,000 块、正文 1,000,000 字符、序列化结果
4 MiB、超时 60 秒。可通过 RAG_PARSE_MAX_FILE_BYTES/MAX_PAGES/MAX_BLOCKS/
MAX_OUTPUT_CHARS/MAX_RESPONSE_BYTES 和 RAG_PARSE_TIMEOUT_SECONDS 调整。

PDF 使用 spawn 子进程，超时后尝试终止/回收，同时限制 pypdf 内容流解压等预算。
这不是 Windows OS 级内存沙箱，不能保证任意恶意 PDF 的峰值内存上限；不应直接
暴露为公网不可信文件处理服务。HTTP 解析超时是网络操作超时加流式阶段经过时间
检查，不是与本地 PDF 相同的进程级强制截止。

当前资料按本机操作者权限处理。病历等个人资料不应混入公共知识库；云端解析、
多用户访问和外网部署前，需要补充脱敏、资源隔离、鉴权及数据保留策略。
