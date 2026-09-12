# Long-paragraph RAG chunking audit

Follow-up: [v5 implements bounded prose and neighboring evidence windows](rag-long-text-v5.md),
with source-coverage and cross-chunk A/B regressions. The observations below are
the historical v4 audit, not the behavior of newly ingested v5 documents.

Audited on 2026-09-11 against the current working tree and
`medical-parent-child-v4`. This is a local behavior audit, not a retrieval-quality
benchmark. The README now embeds the memory consolidation architecture. This
audit does not change the production chunking algorithm or reindex documents.

## Answer

Ordinary long paragraphs already have a bounded fallback, including text with
no punctuation. The main problem is the interaction between protected medical
paragraphs and downstream limits: a paragraph can bypass the chunk size target,
pass validation, and then either fail ingestion or disappear from the evidence
sent to the answering model.

## Current behavior

1. Markdown headings define parent sections. Ordinary paragraphs split at
   sentence boundaries, then at bounded character spans when needed.
2. Children target 250 approximate tokens, with a normal maximum of 400 and
   a minimum merge target of 80. A protected heading, a medical marker anywhere
   in a paragraph, or a dose expression exempts the paragraph from that maximum.
   Evidence-grade and recommendation-strength paragraphs attach to the previous
   unit without a size check.
3. Validation treats oversized atomic chunks as warnings. It verifies individual
   source spans and table-row coverage, but not complete ordinary-text coverage.
4. Dense indexing validates the full embedding input, including document and
   section prefixes. The default limit is named `max_input_tokens=8192`, but the
   default counter charges **one UTF-8 byte per token** as a conservative bound.
   It is not the chunker's approximate count or the provider's actual tokenizer.
5. If LLM reranking is enabled, only the beginning of each contextual passage
   reaches the reranker: 2,000 characters in server wiring, 300 when the class is
   instantiated with its own default. There is no truncation marker.
6. Answer context uses whole child evidence blocks with citations and metadata.
   A block that cannot fit is omitted; an empty result becomes `insufficient`
   with an omission notice. Parent chunks are retrieved into the evidence model
   but their text is not included by the current formatter.
   If some evidence remains, the original status is retained even when the
   omitted block contained the only relevant answer.

## Offline observations

All measurements below use generated text and local fakes. No production corpus,
credentials, or remote model calls are involved.

| Input | Observed result |
|---|---|
| 20,000 Chinese characters, no punctuation | 50 children, each at most 400 approximate tokens; complete source coverage |
| A 20,014-character paragraph containing a medical dose marker | One child, 20,011 approximate tokens; validation succeeds with a warning |
| A long paragraph under `Contraindications` | One child, 6,999 approximate tokens; validation succeeds with a warning |
| A 12,000-character section heading and 379-character body | Body is 94 approximate tokens, but embedding input is 12,452 UTF-8 bytes; chunk validation gives no warning |
| 25 consecutive `Evidence grade:` paragraphs attached to preceding text | One 14,020-character child, 3,505 approximate tokens |
| Long inline and fenced code samples | Each becomes eight children; delimiter completeness is not preserved in every child |
| Remove one 400-character child from the 50-child plain-text example | Validation still succeeds without errors or warnings; this demonstrates a validation gap, not observed loss during normal chunk generation |

The ingestion/context boundary can be reproduced with title `Long`, query
`剂量`, and source `"## Dosage\n剂量：" + "甲" * N + "；只按医嘱使用。"`:

| N | Full embedding input, UTF-8 bytes | Full single-evidence context, UTF-8 bytes | Default behavior |
|---:|---:|---:|---|
| 2,600 | 7,906 | 8,142 | Publishes and fits answer context |
| 2,650 | 8,056 | 8,292 | Publishes, but answer context omits the entire child and returns `insufficient` with an omission notice |
| 2,700 | 8,206 | Not applicable | Fails ingestion before the embedding provider is called; document is marked `FAILED` |

These are fixture-specific boundaries. Titles, section paths, source URLs,
query text, parsing metadata, and additional evidence all consume budget. The
8,192-byte check is an application guard; these results do not establish an
embedding provider's actual token limit.

A second fixture combines the N=2,650 evidence with a short unrelated passage
in a `sufficient` bundle. Formatting omits the relevant long block, retains the
short unrelated one, and still prints `Evidence status: sufficient`, followed
by an omission notice. Consequently, retrieval status and pre-formatting traces
do not describe exactly which evidence reached the model.

The ordinary and protected paragraph fixtures use title `Audit`:

```python
plain = "## Text\n" + "甲乙丙丁" * 5000
protected = "## Text\n剂量说明：" + "甲乙" * 10000 + "；必须经医生评估。"
long_heading = "## " + "A" * 12000 + "\n" + "ordinary sentence. " * 20
```

For the coverage check, remove `children[20]` from the plain fixture's generated
chunks before calling `chunker.validate(document, remaining_chunks)`. The
missing source interval is `[8008:8408]` in normalized document coordinates.

## Recommended changes, in order

### 1. Give every stage compatible size budgets

Keep the 250/400 values as semantic grouping targets, and introduce an explicit
hard budget for complete embedding inputs. Inject a counter appropriate to the
selected embedding model; keep the conservative fallback where no suitable
tokenizer is available. Account for title and section prefixes before allocating
body capacity. Answer-model counting may require a different tokenizer and must
also reserve citations and metadata.

Check oversized protected units before indexing. Report the offending section,
measured size, and available budget. Increasing only
`RAG_EMBEDDING_MAX_INPUT_TOKENS` leaves the independent answer-context limit and
reranker truncation unchanged.

### 2. Protect meaningful units rather than arbitrary whole paragraphs

Use recommendation, condition, dose, population, exception, and attached evidence
grade as structured units. Split long sections between independent units while
keeping qualifiers with the claim they constrain. A keyword appearing anywhere
in a paragraph should not automatically make all its unrelated prose indivisible.

If a smallest safe unit still exceeds the hard budget, expose a clear review
failure instead of silently truncating a dose or condition. Preserve contiguous
source spans; copied context should be marked separately from the cited source
body. Keep the existing whole-row constraints for tables.

### 3. Make retrieved evidence usable beyond the beginning of a passage

Have context assembly return the selected and omitted evidence IDs alongside
the text. Reassess coverage and evidence status after budget selection, and
record delivered evidence in traces. A surviving unrelated passage must not
preserve a sufficient status after the answering evidence is dropped.

Use bounded, query-relevant windows for long reranker candidates, with explicit
window/source metadata. A match near the end must be visible to ranking. For
answer generation, expand a matched child with its adjacent explanatory units
within a budget and deduplicate overlapping evidence. Avoid injecting a whole
parent section, which currently has no length bound.

This is an alternative to blindly adding a fixed percentage of text overlap:
neighbor expansion can retain a needed antecedent or qualifier without repeating
the entire long paragraph in every vector.

### 4. Strengthen invariants and measure retrieval quality

Add ordinary-text coverage checks over non-whitespace source spans, including
missing and duplicated children. Exercise long headings, multilingual text,
unbroken strings, qualifier chains, and delimiter-bearing code. Distinguish a
soft grouping warning from a hard downstream size violation.

Then evaluate boundary-spanning questions and facts near a passage's tail against
fixed expected citations. The offline checks here establish size and visibility
failures; they do not measure how much a new strategy improves answer accuracy.

Any change to persisted chunk boundaries or embedding context should advance
the chunker version and reingest reviewed sources. Existing stored chunks are
not automatically rebuilt by changing this code.

## Validation and implementation references

The focused existing suite passed: **87 tests**, with one existing Chroma
deprecation warning. Command:

```powershell
python -m pytest tests/test_rag_chunking.py tests/test_rag.py tests/test_rag_tables.py tests/test_rag_table_audit.py tests/test_provider_token_budget.py -q
```

- [Chunk grouping, protection, source spans, and validation](../agent/rag/chunking.py)
- [Conservative default budget counter](../agent/rag/limits.py)
- [Embedding admission](../agent/rag/retrieval.py)
- [Ingestion publication and failure handling](../agent/rag/ingestion.py)
- [Reranker passage prefix](../agent/rag/rerank.py)
- [Parent lookup and evidence formatting](../agent/rag/pipeline.py)
- [Default application wiring](../app/server.py)
- [Existing chunking tests](../tests/test_rag_chunking.py)
