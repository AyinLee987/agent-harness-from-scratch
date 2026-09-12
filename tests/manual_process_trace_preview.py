"""Serve the real playground with explicit offline fixtures for manual QA.

Run directly and open http://127.0.0.1:8765. Questions containing ``empty``
return no evidence; ``direct`` skips RAG. Other questions return three
candidates and two final passages. No model, real corpus, or credentials
are loaded, and pytest never starts this server automatically.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlsplit


_PLAYGROUND = Path(__file__).resolve().parents[1] / "web" / "playground.html"


def _row(index: int) -> Dict[str, Any]:
    return {
        "rank": index + 1,
        "chunk_id": "preview-child-" + str(index) + "-" + "x" * 48,
        "document_id": "preview-whole-document-" + str(index) + "-" + "d" * 48,
        "parent_chunk_id": "preview-parent-section-" + str(index) + "-" + "p" * 40,
        "title": "Offline test document " + str(index + 1),
        "section_path": ["Test section", "Sample evidence display"],
        "publisher": "Manual test fixture · Not medical information",
        "source_url": "https://example.test/offline-fixture/" + str(index),
        "text": ("[OFFLINE TEST DATA] This passage only checks the display of chunk text, line breaks, long content, and parent document IDs. It is not medical advice.\n" * (24 if index == 2 else 2))
        + '<script>window.__traceFixtureExecuted = true</script>\n<img src=x onerror="window.__traceFixtureExecuted = true">',
        "bm25_score": 12.3 - index, "dense_score": 0.91 - index * 0.1,
        "rrf_score": 0.03 - index * 0.001, "rerank_score": 6.5 + index,
        "text_truncated": index == 2,
    }


def _frames(task: str, conversation_id: str) -> List[Tuple[str, Dict[str, Any]]]:
    direct = "direct" in task.lower()
    empty = "empty" in task.lower()
    routing = {
        "route": "direct" if direct else "retrieval", "original_task": task,
        "normalized_task": "[OFFLINE TEST NORMALIZATION] " + task, "rewritten": True,
        "needs_retrieval": not direct, "reasoning": "Fixed classification for browser QA. No model was called.",
        "skill_names": [], "router_enabled": True, "phase": "planned",
        "classified_route": "direct" if direct else "retrieval", "routing_source": "model",
        "execution_route": "direct" if direct else "react",
    }
    candidates = [] if empty else [_row(index) for index in range(3)]
    evidence = [] if empty else [dict(candidates[2], rank=1), dict(candidates[1], rank=2)]
    trace = {
        "retrieval_id": "preview-retrieval", "agent_name": "leader", "origin": "initial",
        "query": routing["normalized_task"], "status": "insufficient" if empty else "sufficient",
        "candidate_count": len(candidates), "evidence_count": len(evidence),
        "candidates": candidates, "evidence": evidence,
        "degraded_components": ["dense"] if empty else [],
        "missing_information": ["Offline test: no matching evidence."] if empty else [],
        "payload_truncated": not empty, "candidates_truncated": False,
    }
    frames = [
        ("routing", routing),
        ("start", {"task": task, "root_run_id": "preview-run", "route": routing["route"],
                   "tools": [] if direct else ["medical_evidence_search"], "conversation_id": conversation_id}),
    ]
    if not direct:
        frames.append(("rag_result", trace))
    frames.extend([
        ("think_start", {"step": 0}),
        ("answer", {"text": "[OFFLINE BROWSER TEST] The trace display is complete. All classifications, documents, and chunks above are fixed test data. No model was called. This is not a medical answer."}),
        ("done", {"success": True, "stop_reason": "finished", "steps": 1, "tokens": 0,
                  "root_run_id": "preview-run", "subagents": [], "rag_trace_truncated": False,
                  "conversation_id": conversation_id}),
    ])
    return frames


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request = urlsplit(self.path)
        if request.path in {"/", "/playground", "/playground.html"}:
            self._respond("text/html; charset=utf-8", _PLAYGROUND.read_bytes())
        elif request.path == "/api/health":
            self._json({"status": "ok", "model": "Offline test fixture (no model)", "tools": 1})
        elif request.path == "/api/stream":
            params = parse_qs(request.query)
            frames = _frames(params.get("task", [""])[0], params.get("conversation_id", [""])[0])
            payload = "".join("event: " + name + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n" for name, data in frames)
            self._respond("text/event-stream; charset=utf-8", payload.encode("utf-8"))
        elif request.path.startswith("/api/conversations/"):
            self._json({"title": "Offline trace display test"} if request.path.endswith("/title") else {"messages": []})
        else:
            self.send_error(404)

    def _json(self, payload: Dict[str, Any]) -> None:
        self._respond("application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _respond(self, content_type: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), _Handler)
    print("Offline fixtures only: http://127.0.0.1:8765 (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
