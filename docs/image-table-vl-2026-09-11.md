# PaddleOCR-VL table and upload validation — 2026-09-11

The supplied `test table.png` is an upright 846 x 462 screenshot containing
eight rows and two columns, including its header and total. Ground truth was
read from the original Word document in the same directory and checked against
the image. The six task estimates are 2.5, 1.5, 2, 2, 2.5, and 1.5; the total is 12.

## Live provider calls

All calls used `PaddleOCR-VL-1.6` through the native asynchronous Jobs API.
No chat or embedding provider was called.

| Run | Image options | Local outcome |
| --- | --- | --- |
| 1 | Provider defaults | Exceeded the initial 60-second deadline; remote completion is unknown. |
| 2 | Provider defaults | Completed in about 3.26 seconds, but omitted the numeric column and split one task into two rows. |
| 3 | Orientation classification and document unwarping disabled | Completed in about 59.38 seconds; recovered all eight rows and both columns. |

The timeout was increased to 180 seconds before run 2. No submitted job was
automatically retried; these were three deliberate test submissions. The first
two submissions preceded usable job-ID logging in the test artifact, so their
IDs cannot be reconstructed from that local log. Remote cancellation is not claimed.

Run 3 matched **16/16 cells** after NFKC normalization and removal of whitespace.
This comparison tolerates spacing and fullwidth/halfwidth punctuation; it is
not byte-for-byte equality. All seven numeric entries match exactly. Earlier
OCR mistakes in Windows, Worker, bind-mount, and projects are absent.
The table remains subject to human review, including the inferred first-row
header. One successful screenshot is not an accuracy benchmark, and these
runs do not isolate preprocessing as the sole cause of the quality difference.

## Local RAG and upload checks

The saved successful parse was replayed into an isolated in-memory RAG
repository with a mock embedding provider. It produced one complete table
child chunk. BM25 queries for SandboxFs, Worker, and 12 each found that chunk.
No production corpus, vectors, or embedding cache was changed. Semantic
retrieval quality with the production embedding model was not evaluated.

The upload route and browser script were tested with fake parsers/transports:
raw image upload, editable preview, explicit draft insertion, upload limits,
provider failures, timeout job IDs, and admission held until a disconnected
client's worker actually returns. The browser checks execute the served
playground script using a fake DOM; they do not constitute a manual visual test.
An in-process ASGI check also exercised the actual server route with a fake
parser: the upload returned HTTP 200 and the root page served the upload button.

Validation: full backend suite 1,619 passed, 7 skipped; after the final
Python 3.10-compatible upload timeout adjustment and its additional regression,
163 focused backend cases passed. The browser script suite passed all 41 cases.
Tests ran on the local Python 3.14 runtime; older Python versions were not run
locally. The full suite emitted one existing Chroma deprecation warning.

Local artifacts, excluded from version control under `data/`:

- `data/image-table-vl-20260911/parsed.json`: default-options incomplete result.
- `data/image-table-vl-20260911/parsed-no-unwarp.json`: complete normalized parse.
- `data/image-table-vl-20260911/recognized-table.md`: extracted table.
- `data/image-table-vl-20260911/comparison.json`: cell, shape, and chunk checks.
- `data/image-table-vl-20260911/job-events-no-unwarp.log`: structured job progress.
- `data/image-table-smoke-20260911/source-cells.json`: original-document ground truth.

Credentials and signed download URLs are absent from the published report.
