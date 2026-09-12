# Multimodal parsing and ingestion framework

This stage provides a working parsing/ingestion foundation, not a complete file upload
management system. The chat ReAct loop and existing text ingestion interface remain
independent; user chat attachments are not automatically added to the shared knowledge base.

## Implemented scope

- TXT/Markdown: local UTF-8 parsing preserves text without lossy decoding.
- PDF: local pypdf extraction of the text layer, retaining actual page numbers per page;
  no image API calls or OCR.
- Images/audio: a replaceable DocumentParser interface and the project's http_json adapter.
  Images additionally support the PaddleOCR asynchronous Jobs API. Defaults remain disabled.
- Uploaded PNG/JPEG/WebP images: the served playground's **Read image** action calls
  `POST /api/ocr` and presents editable OCR text. **Use this text** adds it to the draft;
  sending the message is a separate action. Upload previews do not publish corpus documents.
- Source mapping from SourceAsset → ParsedDocument/ContentBlock → existing parent/child chunks.
  Originals are stored separately; SQLite raw_content remains extracted text, without binary data or base64.
- Parsing previews and publication are separate; PDFs, images, and audio require explicit
  review confirmation, and empty results cannot be published.
- Original page numbers, asset IDs, and extraction methods appear in RAG process cards.
  Generated image descriptions carry an additional notice and are not presented as direct
  source text or verified medical facts.

Not yet implemented: general document/audio browser uploads, a persistent parsing job queue, a human review
management page, automatic OCR handoff for scanned PDFs, original-file previews/region
highlighting, video parsing, native image vector search, or multitenant permissions.
SourceRegion bbox is an extension placeholder; the current implementation neither interprets
provider coordinate systems nor uses them to draw highlights.

## PaddleOCR Jobs API and image upload

Set these values in the local `.env`, supply a parser-specific key, and restart
the backend. Existing process environment variables take precedence over `.env`.

```dotenv
RAG_ALLOW_REMOTE_PARSING=1
RAG_IMAGE_PARSER_PROVIDER=paddleocr
RAG_IMAGE_PARSER_BASE_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs
RAG_IMAGE_PARSER_API_KEY=<your parser key>
RAG_IMAGE_PARSER_MODEL=PaddleOCR-VL-1.6
RAG_IMAGE_PARSER_OPTIONS={"useDocOrientationClassify":false,"useDocUnwarping":false}
```

Set the image OCR timeout in `config/agent.yaml`:

```yaml
ocr:
  timeout_seconds: 180.0
```

This positive, finite number applies to image extraction in both the upload
endpoint and parsing CLI. For PaddleOCR it covers submission, polling, and
result download together. It is independent of `RAG_PARSE_TIMEOUT_SECONDS`,
which still controls PDF/audio parsing and the separate upload-body read.
Missing YAML settings default to 180 seconds. `AGENT_CONFIG_PATH` selects an
alternate YAML file. Restart the server after changes: uploads use the startup
configuration, while each CLI invocation loads it afresh. The browser defers to
the backend timeout instead of imposing its former fixed 240-second cutoff.

The adapter accepts the origin or full Jobs URL, so it never appends `/parse`
to the Jobs path. `RAG_IMAGE_PARSER_ENDPOINT` applies only to `http_json`.
The model and key are independent of the chat and embedding models.
Options accept boolean `useDocOrientationClassify`, `useDocUnwarping`,
`useTextlineOrientation`, and `useChartRecognition`. The disabled preprocessing
above recovered all columns in the tested upright screenshot; evaluate rotated
photos separately. Empty options retain the provider's defaults.

The adapter submits multipart `file`, `model`, and `optionalPayload`, then polls
the returned `jobId` and reads the completed JSONL result. It normalizes both
plain OCR and document layout results. Rectangular HTML tables become Markdown
tables; merged, irregular, or incomplete tables are rejected for manual review.
A table without explicit header tags receives a first-row inference warning.
Plain OCR lines are never promoted to verified table cells. Original asset
identity, page number, and available bounding boxes remain in the parsed blocks.
The protocol follows the [official PaddleOCR client](https://github.com/PaddlePaddle/PaddleOCR/blob/main/paddleocr/_api_client/_http.py).

The served playground's **Read image** button sends a raw image body to
`POST /api/ocr` with its image Content-Type. The route returns `text`, `blocks`,
`warnings`, `requires_review`, `parser`, `model`, `source_sha256`, and
`published=false`. It holds at most two OCR slots per server process, enforces
the configured upload byte limit, validates file signatures, and returns an
editable preview. Text enters the chat draft only after **Use this text**;
the draft limit is checked without truncating cells. The preview endpoint uses
temporary in-memory assets. Use the existing parsing/ingestion CLI for durable
source storage and explicitly reviewed corpus publication.

Submission, polling, and result retrieval share one monotonic deadline. Each
network operation receives the remaining time, and response streaming also
checks it. These are bounded network waits, not forced thread termination.
The upload itself has a separate timeout. A disconnected client does not free
a slot while its OCR worker is still running. Requests are not resubmitted
automatically. A timeout returns HTTP 504 with the known `job_id`; retain it
because the provider may still finish the job. A timeout during submission can
leave an unknown remote job with no returned ID. Structured logs record known
job IDs and state changes. Persistent job recovery/cancellation is not yet
implemented. Signed result downloads never receive the API bearer token.

See [the measured table test](image-table-vl-2026-09-11.md) for accuracy and
latency on the supplied sample.

## Installation and configuration

Install the optional dependencies in the existing project environment:

```powershell
python -m pip install -r requirements-parsing.txt
```

PDF parsing requires no base_url or api_key. pypdf is imported lazily; leaving it uninstalled
does not prevent existing chat or TXT/Markdown paths from running.

Both the local .env and version-controlled .env.example contain these settings; put real
credentials only in the local .env:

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

To enable external parsing for a media type, set its PROVIDER=http_json together with
RAG_ALLOW_REMOTE_PARSING=1, then supply the service URL. ENDPOINT is appended to BASE_URL;
for example, https://parser.example/v1 plus /parse becomes https://parser.example/v1/parse.
MODEL is optional. API_KEY does not inherit chat or embedding credentials and may be empty
for a self-hosted local service without authentication. Only HTTPS is allowed except for
loopback addresses. Requests do not follow redirects, use environment proxies, or retry automatically.

**http_json is an interface contract defined by this project, not a universal OCR/ASR protocol.**
Changing only the URL does not make a vision chat API, audio transcription API, or arbitrary
OCR API compatible. After selecting a provider, add an adapter without changing the knowledge
base or chunking layers.

## Parse first, then review and publish

```powershell
python -m app.rag_parse "C:\documents\guide.pdf"
```

This command only parses and saves the original file and structured JSON. It does not construct
an embedding provider or modify the RAG database. PDF parsing is entirely local; explicitly
enabled image/audio parsing sends file content to the configured service. Remote requests use
source.bin as the upload filename, which does not remove patient information within the file itself.

Output includes parser, block_count, requires_review, warnings, and parsed_json. Compare the
parsed_json content with the original, especially drug names, doses, units, decimal points,
negations, and table relationships. After review, reuse this result for ingestion without
calling OCR/ASR again:

```powershell
python -m app.rag_parse "data\rag_assets\<sha256>\parsed-<fingerprint>.json" --from-parsed --publish --reviewed --logical-id "manual/guide" --title "Document title" --publisher "Actual publishing organization" --language zh-CN --jurisdiction CN --version 1
```

--publish uses the existing RAG embedding configuration and may incur external calls and costs;
parsing alone makes no embedding calls. --reviewed is operator confirmation, not an automatic
professional medical review by the system. Original files are stored by SHA-256, and identical
bytes reuse the same original. Parser version, configuration fingerprint, text, and source
locations participate in publication deduplication. API key rotation does not change the parsing
configuration fingerprint; credentials and raw service URLs are not written to parsed results.
Failed publication does not replace the previous ACTIVE document. Originals and parsed results
remain for troubleshooting and are not automatically deleted.

**The CLI is a separate process.** Publication writes to SQLite and the vector cache but does
not refresh in-memory indexes in other running service processes. Restart the RAG service to
load the new version. A future upload interface should call an ingestion coordinator in the
same process or add index-version notifications; a successful database write does not mean every
process can already retrieve the content.

## Image/audio http_json contract

Request: multipart POST, with the original file in the file field and a model field when MODEL
is nonempty. A nonempty API_KEY supplies Authorization: Bearer. Responses must be uncompressed
JSON; an example audio result follows:

```json
{
  "parser_version": "asr-service-v1",
  "blocks": [
    {
      "text": "Transcribed text for testing.",
      "block_type": "transcript",
      "extraction_method": "asr",
      "source_regions": [{"start_seconds": 0.0, "end_seconds": 3.2}]
    }
  ],
  "warnings": []
}
```

Image OCR can use block_type=paragraph and extraction_method=ocr. Model-generated image
descriptions must be labeled image_model_description and cannot claim direct extraction.
The adapter always enforces requires_review. Images without extraction_method are marked
image_unverified, without assuming OCR. The adapter does not accept service-provided original
asset identity, storage paths, review-approval claims, or arbitrary metadata.

Parsers can be replaced through constructor injection. AssetStore offers both local-file and
in-memory implementations. Tests use fake parsers, httpx MockTransport, and in-memory knowledge
bases without external services.

## PDF limitations and resource bounds

pypdf works with PDFs that contain text layers; it is not an OCR engine. Empty/scanned pages may
yield no text, and pages containing images may yield only surrounding text; warnings are retained
in each case. Mixed PDFs do not silently upload missing pages. Extraction alone cannot validate
table reading order, cross-page relationships, formulas, or hidden OCR errors, so all PDFs
require review by default. See the [official pypdf extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html).

Default limits: 20 MiB files, 200 pages, 2,000 blocks, 1,000,000 text characters, 4 MiB serialized
results, and a 60-second timeout. Adjust them through RAG_PARSE_MAX_FILE_BYTES/MAX_PAGES/MAX_BLOCKS/
MAX_OUTPUT_CHARS/MAX_RESPONSE_BYTES and RAG_PARSE_TIMEOUT_SECONDS. Image OCR uses
the separate `ocr.timeout_seconds` setting in `config/agent.yaml` (180 seconds by default).

PDF parsing uses a spawn child process, attempts termination/cleanup on timeout, and also bounds
operations such as pypdf content-stream decompression. This is not a Windows OS-level memory
sandbox and cannot guarantee peak memory limits for arbitrary malicious PDFs; it should not be
exposed directly as a public service for untrusted files. HTTP parsing timeouts combine network
operation timeouts with elapsed-time checks during streaming, rather than the same process-level
forced deadline used for local PDFs.

Documents currently use the local operator's permissions. Personal records such as patient files
should not be mixed into a shared knowledge base. Cloud parsing, multiuser access, and public
network deployment require additional redaction, resource isolation, authentication, and data
retention policies.
