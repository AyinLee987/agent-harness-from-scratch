# Image table parsing smoke test — 2026-09-11

The configured RAG image path is not operational. An independent, single-image call to the configured PaddleOCR service succeeded, but its OCR output omitted the entire effort column and did not provide table structure. These are separate integration and extraction-quality findings.

## Inputs and scope

- Image: `C:/Users/Li Zhuoyang/Desktop/doc/test table.png` (49,152 bytes; service reports 846 by 462 pixels).
- Reference: the `.doc` file in the same directory. Its contiguous UTF-16 table content was extracted using the Word cell delimiters and cross-checked against the supplied image: 8 rows, 2 columns, including header and total.
- Reference effort values: `2.5, 1.5, 2, 2, 2.5, 1.5`, total `12`.
- One remote job was submitted with the configured `PP-OCRv6` model and credentials, following the vendor's native multipart job protocol. Status and JSONL result were fetched from that same job. The source filename was replaced by `source.png`; the original Word file was not uploaded.
- No production configuration, corpus, vector cache, or runtime code was changed. No embedding or answer-model request was made. This was not a successful end-to-end RAG publication test.

## Configuration and protocol findings

| Check | Actual result |
| --- | --- |
| `RAG_IMAGE_PARSER_PROVIDER=enable` | Rejected by `ParsingConfig`: only `disabled` and `http_json` are supported |
| `RAG_ALLOW_REMOTE_PARSING=0` | Remote uploads remain disabled in the normal application path |
| Base URL ends in `/api/v2/ocr/jobs`; endpoint is `/parse` | Current adapter would concatenate `/api/v2/ocr/jobs/parse` |
| Vendor task submission | HTTP 200, application code 0, then job state `done` |
| Project adapter receiving a successful vendor submission response | Offline replay raises `Remote parser returned an invalid or oversized document payload.` because the adapter expects completed `blocks`, not `data.jobId` |

Changing the provider label and remote-upload switch alone will not repair the integration. The existing `http_json` adapter is an explicitly documented project-specific multipart request / completed-block response contract, not a PaddleOCR native adapter.

The vendor's official client implements submit, poll, and fetch, including retrieval of the JSONL result URL without forwarding the API bearer token to object storage: [official HTTP client](https://github.com/PaddlePaddle/PaddleOCR/blob/main/paddleocr/_api_client/_http.py).

## OCR quality on the supplied image

The result has one page with 12 recognized text lines. It contains `rec_texts`, `rec_scores`, recognition polygons, and bounding boxes. It does not contain Markdown/HTML tables or explicit row/column cell structure.

| Reference | Observed OCR |
| --- | --- |
| `人天` | Missing |
| All six effort values and the total `12` | Missing; zero standalone numeric lines |
| `Windows` | `Nindows` |
| `Worker` | `Norker` |
| `bind-mount` | `oind-mount` |
| `projects.projectOf` | `orojects.projectOf` |

The mean reported recognition-line confidence was approximately **0.9833**, despite these errors. It measures confidence for detected lines and does not measure missing-column recall or correctness of table relationships. This result must not be treated as a complete transcription solely because the provider returned success or high scores.

## Suggested next change

Add a separate PaddleOCR adapter that submits a job, polls within a total deadline, fetches bounded results without leaking credentials, and normalizes them into the project's `ParsedDocument`/`ContentBlock` contract with original image locations. Keep OCR-only output explicitly marked as OCR text; do not infer verified table cells merely from its reading order.

For table extraction, compare a document-structure model on the same image against all 16 reference cells, including the effort column, rather than evaluating only recognized text. The official SDK distinguishes ordinary OCR (`PP-OCRv6`) from document parsing (default `PaddleOCR-VL-1.6`): [official SDK usage](https://github.com/PaddlePaddle/PaddleOCR/blob/main/api_sdk/typescript/README.md). Model choice alone is not evidence that the missing values will be recovered; that requires another measured test.

## Local artifacts

Sanitized results are in `data/image-table-smoke-20260911/`:

- `submission.json`: status and the single submitted job ID.
- `ocr-result.json`: recognized text, confidence, and coordinates; resource URLs redacted.
- `source-cells.json`: extracted reference cells.
- `recognized-text.txt`: the actual recognized text lines.
- `summary.json`: comparison and integration findings.

API credentials and signed resource URLs are excluded from these saved artifacts.
