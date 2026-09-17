# Bounded long-text chunks and neighboring evidence

Implemented on 2026-09-12 as `medical-parent-child-v5`. Chunking and source-window
assembly use local deterministic code, with no LLM calls. Existing embedding,
query, reranking, and answer providers retain their own normal costs.

## What changed

Plain prose, including paragraphs containing medical markers, is divided into
continuous core slices. The defaults remain a 250-approximate-token target,
400-token maximum, and 80-token small-tail merge threshold. The complete embedding
input also has an independent hard budget, including document and section labels.
Server and corpus-import wiring share this budget with the dense retriever.

Within the latter half of the target window, splitting prefers paragraph endings,
sentence endings, separator punctuation, and whitespace. If none fits, it looks
again before the hard maximum, then falls back to a length cut. A sentence ending
between the target and maximum is therefore retained as a boundary. Simple decimal
and abbreviation rules prevent obvious false English sentence endings.

Each ordinary parent's child slices satisfy all of these conditions:

- The first child starts at the parent's first character.
- Consecutive children meet exactly, without gaps or overlapping core text.
- The last child ends at the parent's last character.
- Each child equals its corresponding normalized source slice.
- Concatenating child bodies exactly reconstructs the parent, including internal
  whitespace. Missing, duplicated, or altered children fail validation.

This is a guarantee about normalized parent prose. The existing normalizer can
change character forms and trailing whitespace; `Document.raw_content` retains
the original text. Headings remain structural context, and tables retain their
separate row/header/source-span rules.

## Retrieval and answer context

The vector index embeds each core once with its document/section labels. Each
plain child also stores a `context_spans` reference covering the preceding core,
the matched core, and the following core within the same parent. It stores
positions rather than repeated embedding text.

```mermaid
flowchart TD
    A[Original text and normalized source] --> B[Bounded continuous core slices]
    B --> C[Validate complete parent coverage]
    C --> D[Index core text and labels]
    D --> E[Retrieve and rerank matching cores]
    E --> F[Read preceding and following cores from the same parent]
    F --> G[Merge overlapping source windows]
    G --> H{Complete rendered windows fit the budget?}
    H -->|Yes| I[Deliver text, source positions, and citations]
    H -->|Not all fit| J["Omit whole windows<br/>Only sufficient becomes insufficient<br/>Preserve conflicting, stale, and other states"]
    I --> K[Record actual delivered evidence]
    J --> K
```

`assemble_evidence_context()` returns an `EvidenceContext` containing the rendered
text, final status, selected and omitted core IDs, and the actual source windows.
`format_evidence_context()` remains a compatible string-returning wrapper.

The stored child and its citation are not overwritten with neighboring text.
Rendered source windows explicitly name the parent, matched chunk IDs, and the
normalized character interval. Multiple overlapping hits from one parent can
share one citation window; neighbors do not become additional independently
retrieved evidence. Different source documents are not collapsed merely because
their words match.

The entire merged result is checked first, avoiding temporary omission notices
that would otherwise prevent an exactly fitting result from being selected.
When only a subset fits, complete windows are selected in retrieval order. A
missing window changes `sufficient` to `insufficient`; known conflicts and stale
states remain visible. A window is never silently reduced to its isolated core.

Parsed material retains separate provenance for the core and its context window.
An added neighboring image description therefore brings its extraction warning
and source pages with it. Population mention tags also include the local window
for retrieval filtering; these are relevance tags, not a judgment of clinical
eligibility. Ordinary windows do not cross headings, table parents, or document
versions. Tables continue to use whole row groups rather than plain-text windows.

Initial context and follow-up searches emit one retrieval trace after assembly.
The original candidate/core diagnostics remain available, and a bounded `delivery`
section records final status, selected/omitted IDs, actual text, citation indices,
and source intervals. The same trace payload limit applies to both parts.

## Long-text checks

All inputs were synthetic and all providers local fakes. With default v5 settings:

| Input | Input characters | Child cores | Largest approximate core tokens | Largest embedding input, UTF-8 bytes |
|---|---:|---:|---:|---:|
| Chinese sentences | 12,000 | 47 | 256 | 892 |
| English sentences | 43,000 | 43 | 365 | 1,543 |
| Chinese without punctuation | 10,000 | 25 | 400 | 1,282 |
| Paragraph repeatedly containing a dose expression | 12,000 | 43 | 232 | 824 |

Every normalized parent was reconstructed exactly. The English fixture's final
space is removed by the existing document normalization, before chunking. The
embedding byte figures use the default conservative counter, not a claim about
a remote model's exact tokenizer.

An additional 20,014-character medical paragraph that formerly remained one
oversized atomic chunk produced 51 bounded cores, each at most 400 approximate
tokens, with exact parent reconstruction.

## The A + B boundary experiment

The fixtures place these two facts in long paragraphs without line breaks:

- A: `The instrument Helios is registered under identifier QZ-417.`
- B: `Identifier QZ-417 has calibration value 73 nanounits.`

The question is `What is the calibration value for Helios?` Neither isolated fact
contains the complete entity-to-answer connection. With the default 250/400
settings, a 20,345-character paragraph (60,805 UTF-8 bytes) produces 69 cores.
Its largest embedding input is 1,005 bytes:

| Forced retrieved core | Core interval | Delivered neighboring interval | Both facts delivered? |
|---|---|---|---|
| A only | `[10000,10291)` | `[9735,10620)` | Yes |
| B only | `[10291,10620)` | `[10000,10915)` | Yes |

An additional 15,915-character fixture uses a deliberately small test budget to
create 401 cores and stress the same boundary behavior:

| Forced retrieved core | Core interval | Delivered neighboring interval | Both facts delivered? |
|---|---|---|---|
| A only | `[7400,7461)` | `[7363,7515)` | Yes |
| B only | `[7461,7515)` | `[7400,7557)` | Yes |

The retriever is pinned to exactly one core in both directions. A local fake answer
model emits `73 nanounits [E1]` only when both exact facts occur in its actual system
evidence. It returns `INSUFFICIENT_EVIDENCE` for either fact alone. Removing the
context-window metadata in a copied negative-control bundle reproduces that
refusal through the same formatter.

The positive test runs through `RAGContextProvider` and `ReActAgent`, not just a
helper returning a string. It also checks that core text and citations are
unchanged and that the delivered windows match original source positions.
This measures context delivery, not real-model answer accuracy or retrieval recall.

## Validation and migration

Regression coverage includes missing/duplicated source slices, no-punctuation
text, punctuation between target and maximum, long metadata, an input budget too
small for one character, overlapping hits, exact-fit assembly, cross-parent and
version isolation, population mentions across a cut, parsed-source warnings,
whole-window omission, and bounded delivery traces.

Run the focused checks from the repository root:

```powershell
python -m pytest tests/test_rag_chunking.py tests/test_rag_chunking_windows.py tests/test_rag_long_text.py tests/test_rag_context_windows.py tests/test_rag_delivery_trace.py tests/test_rag_tables.py tests/test_rag_trace.py tests/test_parsed_ingestion.py -q
```

The full regression run passed 1,884 tests, with two skips and one existing Chroma
deprecation warning. After the final review fixes, 241 focused integration checks
and 13 long-text cases passed against the final runtime code.

Existing persisted chunks need reingestion to gain v5 boundaries and context
metadata. Legacy chunks remain readable through the core-only path. This work did
not rewrite the production corpus, restart the server, or call real model APIs.
Reingestion can require new embeddings for changed text.

Neighboring windows preserve local context; they cannot guarantee that every
relevant condition in an arbitrarily long section has been read. A large table
row remains indivisible, and a too-large complete context window is explicitly
omitted. The existing reranker still has its configured passage-character cap;
this change does not claim to remove all ranking limitations.
