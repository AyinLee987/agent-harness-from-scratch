# Agent Playgrounds

The project contains two frontends:

- `playground.html` is served by FastAPI at `http://127.0.0.1:8000`. It calls
  the real Python backend and streams one Leader run. When the Leader chooses
  its delegation tools, Subagent task cards appear inside the same trajectory.
- `src/` is a separate deterministic browser-only React demo. It does not call
  the Python backend and remains useful for static hosting.

## Backend-connected playground

Open the FastAPI server's root URL to use `playground.html`. The page is
self-contained: no frontend build, external CDN, or additional browser
dependencies are required. It includes searchable conversation history, safe
Markdown answers, collapsible tool and Subagent details, runtime metrics,
light/dark themes, and a responsive layout. Example cards fill the composer;
the task runs only after you send it.

Expand a turn's **执行过程** to inspect the backend's structured decisions and
retrieval evidence:

- **意图识别结果** shows the selected route, original and normalized questions,
  routing rationale, automatic-retrieval decision, and selected Skills. Disabled,
  fallback, static, and escalated routes are labeled explicitly; these fields
  describe execution decisions, not the model's private chain of thought.
- Each **RAG 检索** card represents one retrieval call, with its query, agent,
  evidence status, candidate/final counts, and any degraded components or missing
  information. Final evidence is listed first; expand **查看召回候选（重排前）**
  to inspect the fused candidates before reranking.
- Expand a chunk to read its text, section, source, available retrieval scores,
  **父文档 ID (`document_id`)**, **子 chunk ID (`chunk_id`)**, and
  **父章节 chunk ID (`parent_chunk_id`)**. The document ID and parent-section ID
  refer to different levels of the corpus; neither is inferred from the title.
- Parsed-media chunks additionally show the source asset ID, available PDF page
  range, and extraction method. Model-generated or unverified image text is
  labeled explicitly. Original-file upload and region preview are not implemented
  by this parsing scaffold; see [the parsing guide](../docs/multimodal-ingestion.md).
- Source content is displayed as literal text, and source links allow only
  HTTP(S). Truncated routing text, payloads, evidence lists, chunk text, and
  metadata are marked explicitly; truncated IDs must not be treated as complete
  lookup keys. The IDs and text wrap on small screens, and all disclosure
  controls use native keyboard-accessible `details`/`summary` elements.

The frontend consumes `routing` and `rag_result` SSE events. Worker retrievals
can also arrive in `done.subagents[].rag_results` at completion; those are not
promised as live Worker progress. Retrieval IDs deduplicate repeated updates.
A direct answer with no retrieval does not create a synthetic RAG card. Older
backends that omit these events continue to show their existing execution trace.

Conversation export downloads the currently displayed messages as Markdown.
Execution details and metrics describe the current live run; reloading history
restores messages, not previously displayed runtime traces. Stop disconnects
the output stream; a synchronous tool already executing may still finish.

Run the dependency-free frontend regressions from the repository root with
Node.js 18 or later:

```bash
node --test web/tests/playground.test.cjs
```

The tests load the actual inline script from `playground.html` and use fake
responses for request races, fragmented SSE, error states, Markdown safety,
routing, RAG metadata and content safety, truncation, and trace isolation.
They do not call a model. The React build below tests the separate demo.

## React demo

An interactive, browser-only demo of
[agent-harness-from-scratch](../). It runs a deterministic TypeScript mock of the
Python ReAct agent — the same think → act → observe loop, tool abstraction, and
run stats — with **no backend and no API key**.

## Develop

```bash
cd web
npm install
npm run dev      # http://localhost:5173
```

## Build

```bash
npm run build    # outputs static files to web/dist/
npm run preview  # serve the production build locally
```

## Deploy

`web/dist/` is a static bundle — host it anywhere:

- **Vercel / Netlify**: set the project root to `web/`, build command
  `npm run build`, output dir `dist`.
- **GitHub Pages**: publish `web/dist/` (the Vite `base: "./"` makes it work from
  any subpath).

Then paste the live URL into the root `README.md` under **Live demo**.

## What it demonstrates

- The `think() → act() → observe()` loop, with each step rendered as it happens.
- A typed tool abstraction with auto-generated JSON schemas (calculator,
  web-search stub, datetime).
- Run stats: steps, estimated tokens, stop reason, success badge.
