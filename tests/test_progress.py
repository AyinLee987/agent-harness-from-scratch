"""Different arguments cannot hide stalled reads, and writes never use caches."""
import json

from agent import LLMResponse, ObservationProgress, Pagination, ReActAgent, RecoverableToolError, ToolCall, ToolRegistry, Usage, tool


class Actions:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.requests = []

    def chat(self, messages, tools=None):
        self.requests.append((messages, tools))
        value = next(self.actions)
        if isinstance(value, tuple):
            return LLMResponse(tool_calls=[ToolCall(str(len(self.requests)), value[0], value[1])], usage=Usage(10, 5))
        return LLMResponse(content=value, usage=Usage(10, 5))


def test_different_search_arguments_stop_on_four_unchanged_observations():
    calls = []
    @tool
    def search(query: str) -> str:
        calls.append(query)
        return '{"documents":[],"revision":1}'
    result = ReActAgent(Actions([("search", {"query": str(i)}) for i in range(10)]), ToolRegistry([search]),
                        progress_policy=ObservationProgress(read_only_tools=("search",))).run("Find a document")
    assert len(calls) == 4
    assert not result.success
    assert "loop_detected: unchanged observation" in result.stop_reason


def test_identical_write_acknowledgements_are_not_treated_as_stalled_reads():
    writes = []
    @tool
    def save(value: str) -> str:
        writes.append(value)
        return '{"saved":true}'
    llm = Actions([("save", {"value": str(i)}) for i in range(6)] + ["saved six distinct records"])
    result = ReActAgent(llm, ToolRegistry([save]), progress_policy=ObservationProgress()).run("Save six records")
    assert result.success and len(writes) == 6


def test_terminal_page_is_cached_without_reexecuting_the_collection():
    cursors = []
    @tool
    def pages(cursor: str = "START") -> str:
        cursors.append(cursor)
        return json.dumps({"ids": ["A"] if cursor == "START" else ["B"], "next": "c1" if cursor == "START" else None})
    llm = Actions([("pages", {}), ("pages", {"cursor": "c1"}), ("pages", {}), "A,B"])
    result = ReActAgent(llm, ToolRegistry([pages]), progress_policy=ObservationProgress(
        pagination={"pages": Pagination(items_field="ids")})).run("Read all pages")
    assert result.success and cursors == ["START", "c1"]
    cached = json.loads(result.trajectory[2]["tool_calls"][0]["observation"])
    assert cached["cached"] is True and cached["ids"] == ["A", "B"]
    assert llm.requests[2][1] == []


def test_new_observation_later_in_one_batch_clears_stall_and_preserves_final_answer():
    @tool
    def search(query: str) -> str:
        return json.dumps({"documents": ["D1"] if query == "found" else []})

    class Model:
        count = 0

        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall(str(index), "search", {"query": query})
                    for index, query in enumerate(["a", "b", "c", "d", "found"])], usage=Usage(10, 5))
            return LLMResponse(content="Found document D1", usage=Usage(10, 5))

    model = Model()
    result = ReActAgent(model, ToolRegistry([search]),
        progress_policy=ObservationProgress(read_only_tools=("search",))).run("Find D1")
    assert result.success and result.answer == "Found document D1"
    assert model.count == 2 and len(result.trajectory[0]["tool_calls"]) == 5


def test_error_after_stalled_reads_allows_error_reflection():
    @tool
    def search(query: str) -> str:
        if query == "error":
            raise RecoverableToolError("Service unavailable")
        return '{"documents":[]}'

    class Model:
        count = 0

        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall(str(index), "search", {"query": query})
                    for index, query in enumerate(["a", "b", "c", "d", "error"])], usage=Usage(10, 5))
            if self.count == 2:
                assert tools is None
                return LLMResponse(content="The last request failed; report it honestly.", usage=Usage(10, 5))
            return LLMResponse(content="No documents were obtained; the service failed.", usage=Usage(10, 5))

    model = Model()
    result = ReActAgent(model, ToolRegistry([search]),
        progress_policy=ObservationProgress(read_only_tools=("search",))).run("Find a document")
    assert result.success and model.count == 3
    assert result.trajectory[0]["tool_calls"][-1]["ok"] is False
    assert result.trajectory[1]["observation"] == "reflection"


def test_undeclared_write_after_stalled_reads_is_not_suppressed_or_cached():
    writes = []

    @tool
    def search(query: str) -> str:
        return '{"documents":[]}'

    @tool
    def save(value: str) -> str:
        writes.append(value)
        return '{"saved":true}'

    class Model:
        count = 0

        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall(str(index), "search", {"query": str(index)})
                    for index in range(4)] + [ToolCall("write", "save", {"value": "record"})], usage=Usage(10, 5))
            return LLMResponse(content="Saved record", usage=Usage(10, 5))

    result = ReActAgent(Model(), ToolRegistry([search, save]),
        progress_policy=ObservationProgress(read_only_tools=("search",))).run("Save record after searching")
    assert result.success and writes == ["record"] and result.answer == "Saved record"


def test_premature_pagination_completion_is_rejected_until_terminal_page_is_observed():
    cursors = []

    @tool
    def pages(cursor: str = "START") -> str:
        cursors.append(cursor)
        if cursor == "START":
            return '{"ids":["T1","T2"],"next":"c1"}'
        if cursor == "c1" and cursors.count("c1") == 1:
            return '{"ids":["T2"],"next":"c1"}'
        if cursor == "c1":
            return '{"ids":["T3"],"next":"c2"}'
        assert cursor == "c2"
        return '{"ids":["T4"],"next":null}'

    model = Actions([
        ("pages", {}), ("pages", {"cursor": "c1"}),
        '{"complete":true,"ids":["T1","T2"]}',
        ("pages", {"cursor": "c1"}), ("pages", {"cursor": "c2"}),
        '{"complete":true,"ids":["T1","T2","T3","T4"]}',
    ])
    result = ReActAgent(model, ToolRegistry([pages]), progress_policy=ObservationProgress(
        pagination={"pages": Pagination(items_field="ids")})).run("Read every ID")
    assert result.success and json.loads(result.answer)["ids"] == ["T1", "T2", "T3", "T4"]
    assert cursors == ["START", "c1", "c1", "c2"]
    correction = result.trajectory[2]["observation"]
    assert correction.startswith("Pagination is incomplete")
    assert '"next_arguments": {"cursor": "c1"}' in correction
    assert '"collected_items": ["T1", "T2"]' in correction
    assert any(message.get("content") == correction for message in model.requests[3][0])
    assert model.requests[-1][1] == []


def test_pagination_never_accepts_success_without_terminal_and_keeps_step_limit():
    cursors = []

    @tool
    def pages(cursor: str = "START") -> str:
        cursors.append(cursor)
        return '{"ids":["T1"],"next":"c1"}'

    # Even a model repeatedly returning ordinary prose cannot bypass the
    # state check; completion is independent of an answer's JSON vocabulary.
    model = Actions([("pages", {})] + ["All IDs have been collected"] * 5)
    result = ReActAgent(model, ToolRegistry([pages]), max_steps=5, progress_policy=ObservationProgress(
        pagination={"pages": Pagination(items_field="ids")})).run("Read every ID")
    assert not result.success and result.steps == 5 and len(model.requests) == 5
    assert result.stop_reason.startswith("budget:")
    assert cursors == ["START"]
    assert "Pagination is incomplete" in result.answer
    assert all(step["observation"] != "final_answer" for step in result.trajectory)


def test_unstarted_pagination_does_not_block_an_unrelated_final_answer():
    @tool
    def pages(cursor: str = "START") -> str:
        raise AssertionError("This question does not require pagination")

    result = ReActAgent(Actions(["Hello"]), ToolRegistry([pages]), progress_policy=ObservationProgress(
        pagination={"pages": Pagination()})).run("Say hello")
    assert result.success and result.answer == "Hello"
