# Agent Playgrounds

The project contains two frontends:

- `playground.html` is served by FastAPI at `http://127.0.0.1:8000`. It calls
  the real Python backend and streams one Leader run. When the Leader chooses
  its delegation tools, Subagent task cards appear inside the same trajectory.
- `src/` is a separate deterministic browser-only React demo. It does not call
  the Python backend and remains useful for static hosting.

## Backend-connected playground

The checked-in configuration requires sign-in and currently allows account
creation on the sign-in page. An administrator can also provision an account
with `python -m app.users USERNAME` from the repository root. Set
`auth.allow_registration: false` in `config/agent.yaml` and restart to require
administrator provisioning. Browser conversation metadata is keyed
by user ID, and the backend scopes conversation history, memory, Jobs, and
checkpoint access to the authenticated account. Sessions use an HttpOnly cookie.
Use the same origin as the backend. See [account setup and current isolation limits](../docs/auth-and-sandboxes.md).

Open the FastAPI server's root URL to use `playground.html`. The page is
self-contained: no frontend build, external CDN, or additional browser
dependencies are required. It includes searchable conversation history, safe
Markdown answers, collapsible tool and Subagent details, runtime metrics,
light/dark themes, and a responsive layout. Example cards fill the composer;
the task runs only after you send it.

The backend admits runs and resumes through an asynchronous queue. The checked-in
limit is 64 waiting requests; an excess request receives HTTP 503 with
`Retry-After: 1`. Resume waits for admission before checking checkpoint ownership,
so a missing or already claimed task can wait before returning 404/409. See
[concurrency settings and current limits](../README.md#concurrency--observability).

While a turn is running, the composer sends **additional requirements** to the
same task as soon as its request ID is available. Each submission shows **Waiting**,
**Submitted to model**, or **Unprocessed**, with rejection and budget reasons when
available. Current model calls and complete tool batches finish before the Leader
applies queued requirements; existing actions are not rolled back. Requirements
do not reset the task's step or token budget.

If a receipt cannot be confirmed, **Retry same submission** reuses its submission
ID to avoid duplicates. Pending receipts refresh while the turn runs, and completion
reconciles the saved queue; disconnected turns
offer **Check status** for pending receipts. Earlier answer drafts superseded by
new requirements remain labeled in the execution trace, separate from the final
answer. Worker cards show the instruction version used when the backend supplies
it; already dispatched Workers continue their original tasks for Leader review.

With a configured sandbox, attach up to four PDF or image files to a message
(20 MiB each, 40 MiB combined). Sending uses multipart `POST /api/stream` and
stores originals under `/session/upload` in the signed-in conversation's sandbox.
Available extracted text is provided to that run as untrusted context;
attachments do not become shared RAG documents. The default sandbox file mode
is ephemeral, so see
[file location and retention](../docs/sandbox-file-platform.md) before relying
on a saved file after the sandbox is destroyed.

**Read image** uploads a PNG/JPEG/WebP (up to 20 MiB) to the configured OCR service.
Review and edit the extracted text, then select **Use this text** to add it to
your draft. It does not send the message or publish a knowledge-base document.
This requires the backend image parser and remote parsing to be enabled; see
[the parsing guide](../docs/multimodal-ingestion.md). The static React demo does
not implement uploads.

Set `ocr.timeout_seconds` in `config/agent.yaml` for image extraction (default
180 seconds), then restart the backend. The browser waits for the backend's
result or timeout and does not impose a separate fixed OCR deadline.

Expand a turn's **Execution trace** to inspect the backend's structured decisions and
retrieval evidence:

- **Intent classification** shows the selected route, original and normalized questions,
  routing rationale, automatic-retrieval decision, and selected Skills. Disabled,
  fallback, static, and escalated routes are labeled explicitly; these fields
  describe execution decisions, not the model's private chain of thought.
- Each **RAG retrieval** card represents one retrieval call, with its query, agent,
  evidence status, candidate/final counts, and any degraded components or missing
  information. **Retrieval delivery windows** show the actual formatter windows,
  their `[E#]` labels, source coordinates, and selected or omitted chunks.
  Reranked evidence uses separate `#rank` labels; expand
  **View candidates (before reranking)** to inspect the fused candidates.
- Expand a chunk to read its text, section, source, available retrieval scores,
  **Parent document ID (`document_id`)**, **Child chunk ID (`chunk_id`)**, and
  **Parent section chunk ID (`parent_chunk_id`)**. The document ID and parent-section ID
  refer to different levels of the corpus; neither is inferred from the title.
- Parsed-media chunks additionally show the source asset ID, available PDF page
  range, and extraction method. Model-generated or unverified image text is
  labeled explicitly. Region previews are not implemented; see
  [the parsing guide](../docs/multimodal-ingestion.md).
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

Answer citations such as `[E1]` open and focus a source window in **Sources for
this answer**. Each answer has its own mapping, supplied by the Leader's final
response; Worker evidence and other turns cannot resolve its labels. The server
saves a bounded source snapshot with the answer, including source versions and
the full window's available page and extraction metadata. Refreshing history and
exporting Markdown retain that snapshot even if the corpus changes. Missing,
ambiguous, or legacy citations without a saved mapping are shown as unavailable;
the UI never infers a citation number from a retrieval rank. Citations inside
code and ordinary Markdown links remain literal or retain their link behavior.

Source snapshots record formatter delivery, not claim-support validation or the
exact input after later context compression. Truncation is visible. Display-only
snapshots are excluded from future model requests.

Conversation export downloads the displayed messages and saved sources as Markdown.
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
routing, RAG metadata and content safety, truncation, trace isolation, answer
citation scopes, history restoration, keyboard navigation, and source export.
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
