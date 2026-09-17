"""Exercise the pinned Cube wire contract without contacting or executing a VM."""

from __future__ import annotations

import base64
import json
import re
import time

import httpx
import pytest

from agent.sandbox import provider as module
from agent.sandbox.provider import CubeSandboxProvider, SandboxCreationRejected, _LimitedStream
from agent.sandbox.store import SandboxRecord, SandboxState


@pytest.fixture(autouse=True)
def optional_sdk():
    pytest.importorskip("cubesandbox")


def record():
    return SandboxRecord("slot", "owner", "lease", SandboxState.CREATING, time.time() + 60)


def remote():
    return {"sandboxID": "sandbox-1", "templateID": "template-1", "trafficAccessToken": "private-token"}


def provider(handler, **kwargs):
    return CubeSandboxProvider(api_url="https://control.invalid", template_id="template-1",
                               transport=httpx.MockTransport(handler), **kwargs)


def test_create_sends_api_network_names_and_template_resource_contract():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(201, json=remote())

    actual = provider(handler, api_key="test-api-key").create(record())
    request = requests[0]
    payload = json.loads(request.content)
    assert actual == remote()
    assert request.url.path == "/sandboxes"
    assert request.headers["X-API-Key"] == "test-api-key"
    assert payload["network"] == {"allowPublicTraffic": False, "denyOut": ["0.0.0.0/0", "::/0"]}
    assert payload["allow_internet_access"] is False
    assert payload["lifecycle"] == {"onTimeout": "kill", "autoResume": False}
    assert payload["metadata"] == {"harness_slot": "slot", "harness_owner": "owner", "harness_session": "default"}
    assert "cpuCount" not in payload and "memoryMB" not in payload
    assert 0 < request.extensions["timeout"]["read"] <= 5


def test_internet_opt_in_keeps_private_ingress():
    payloads = []

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(201, json=remote())

    provider(handler, allow_internet_access=True).create(record())
    assert payloads[0]["network"] == {"allowPublicTraffic": False}
    assert payloads[0]["allow_internet_access"] is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 429])
def test_definite_creation_rejection_is_distinct_from_uncertain_failure(status):
    with pytest.raises(SandboxCreationRejected):
        provider(lambda request: httpx.Response(status)).create(record())


@pytest.mark.parametrize("status", [409, 500, 502, 503])
def test_uncertain_creation_failure_preserves_http_error_for_reconciliation(status):
    with pytest.raises(httpx.HTTPStatusError):
        provider(lambda request: httpx.Response(status)).create(record())


def execution_handler(data_handler, info=None):
    def handler(request):
        if request.url.path.endswith("/connect"):
            return httpx.Response(200, json={"sandboxID": "sandbox-1", "templateID": "template-1"})
        if request.url.path == "/sandboxes/sandbox-1":
            return httpx.Response(200, json=info if info is not None else {"cpuMilli": 500, "cpuCount": 0, "memoryMB": 512})
        return data_handler(request)
    return handler


def test_execute_preserves_private_token_proxy_host_and_timeouts_and_parses_sdk_output():
    requests = []

    def data_handler(request):
        requests.append(request)
        events = [
            {"type": "stdout", "text": "hello\n"},
            {"type": "stderr", "text": "warning\n"},
            {"type": "result", "text": "42", "is_main_result": True},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(event) for event in events))

    backend = provider(execution_handler(data_handler), proxy_node_ip="192.0.2.1", proxy_port=18080,
                       api_key="test-api-key")
    payload = {"code": "print('user code stays encoded')"}
    result = backend.execute(remote(), "python", payload, timeout=2)
    assert result == {"stdout": "hello\n", "stderr": "warning\n", "text": "42", "error": None}
    request = requests[0]
    assert request.url.host == "192.0.2.1" and request.url.port == 18080
    assert request.headers["Host"] == "49999-sandbox-1.cube.app"
    assert request.headers["e2b-traffic-access-token"] == "private-token"
    assert request.headers["X-API-Key"] == "test-api-key"
    assert all(0 < timeout <= 2 for timeout in request.extensions["timeout"].values())
    code = json.loads(request.content)["code"]
    encoded = re.search(r"b64decode\('([^']+)'\)", code).group(1)
    assert json.loads(base64.b64decode(encoded)) == payload
    assert payload["code"] not in code


def test_guest_error_uses_sdk_error_fields():
    def data_handler(request):
        return httpx.Response(200, json={"type": "error", "name": "ValueError", "value": "guest failed"})

    result = provider(execution_handler(data_handler)).execute(remote(), "python", {"code": "bad()"}, 2)
    assert result["error"] == {"name": "ValueError", "value": "guest failed"}


@pytest.mark.parametrize("info, message", [
    ({"cpuMilli": 3000, "memoryMB": 512}, "CPU"),
    ({"cpuCount": 2, "memoryMB": 2048}, "memory"),
    ({"memoryMB": 512}, "CPU"),
    ({"cpuCount": 2}, "memory"),
    ({"cpuCount": True, "memoryMB": 512}, "CPU"),
])
def test_template_allocation_is_validated_before_any_guest_execution(info, message):
    def unexpected(request):
        raise AssertionError("Guest execution must not start for invalid allocation.")

    with pytest.raises(ValueError, match=message):
        provider(execution_handler(unexpected, info)).execute(remote(), "python", {"code": "pass"}, 2)


def test_missing_private_token_prevents_guest_execution():
    def unexpected(request):
        raise AssertionError("Guest execution must require private ingress.")

    with pytest.raises(ValueError, match="private traffic"):
        provider(execution_handler(unexpected)).execute({"sandboxID": "sandbox-1"}, "python", {"code": "pass"}, 2)


def test_connect_cannot_switch_the_remote_sandbox_identity():
    with pytest.raises(ValueError, match="unexpected sandbox"):
        provider(lambda request: httpx.Response(200, json={"sandboxID": "different"})).execute(
            remote(), "python", {"code": "pass"}, 2,
        )


def test_guest_redirect_is_rejected_without_forwarding_credentials():
    calls = []

    def data_handler(request):
        calls.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://attacker.invalid/collect"})

    with pytest.raises(httpx.HTTPStatusError):
        provider(execution_handler(data_handler), api_key="test-key").execute(remote(), "python", {"code": "pass"}, 2)
    assert calls == ["49999-sandbox-1.cube.app"]


def test_guest_output_is_limited_before_returning_sdk_result():
    def data_handler(request):
        return httpx.Response(200, json={"type": "stdout", "text": "x" * 256})

    with pytest.raises(ValueError, match="configured limit"):
        provider(execution_handler(data_handler), max_output_bytes=128).execute(remote(), "python", {"code": "pass"}, 2)


class Parts(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


def test_wire_byte_limit_rejects_unterminated_json_before_sdk_buffers_it():
    stream = Parts([b"x" * 40000, b"x" * 40000])

    def data_handler(request):
        return httpx.Response(200, stream=stream)

    with pytest.raises(ValueError, match="transport limit"):
        provider(execution_handler(data_handler), max_output_bytes=128).execute(remote(), "python", {"code": "pass"}, 2)
    assert stream.closed


def test_small_chunks_cannot_extend_total_stream_deadline(monkeypatch):
    now = [0.0]

    def chunks():
        now[0] = 0.4
        yield b"a"
        now[0] = 0.8
        yield b"b"
        now[0] = 1.2
        yield b"c"

    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    stream = _LimitedStream(Parts(chunks()), maximum=100, deadline=1.0)
    iterator = iter(stream)
    assert next(iterator) == b"a"
    assert next(iterator) == b"b"
    with pytest.raises(TimeoutError, match="total deadline"):
        next(iterator)


def test_control_response_has_total_deadline_even_if_small_chunks_keep_arriving(monkeypatch):
    now = [0.0]

    def chunks():
        yield b"["
        now[0] = 6.0
        yield b"]"

    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    with pytest.raises(TimeoutError, match="total deadline"):
        provider(lambda request: httpx.Response(200, stream=Parts(chunks()))).find(record())


def test_find_skips_unrelated_or_null_metadata_and_requires_both_ownership_fields():
    match = {"sandboxID": "one", "metadata": {"harness_slot": "slot", "harness_owner": "owner"}}
    rows = [{"sandboxID": "other", "metadata": None}, match,
            {"sandboxID": "wrong", "metadata": {"harness_slot": "slot", "harness_owner": "another"}}]
    assert provider(lambda request: httpx.Response(200, json=rows)).find(record()) == [match]


@pytest.mark.parametrize("status", [204, 404, 410])
def test_kill_treats_already_absent_as_success(status):
    provider(lambda request: httpx.Response(status)).kill(remote())


@pytest.mark.parametrize("invalid", ["../escape", "bad/id", "https://other", ""])
def test_invalid_remote_id_never_reaches_transport(invalid):
    def unexpected(request):
        raise AssertionError("Invalid remote ID must fail before transport.")

    with pytest.raises(ValueError, match="identifier"):
        provider(unexpected).kill({"sandboxID": invalid})


@pytest.mark.parametrize("platform", ["", "other", "LOCAL", " local "])
def test_unknown_file_platform_fails_at_construction(platform):
    with pytest.raises(ValueError, match="SANDBOX_FILE_PLATFORM"):
        provider(lambda request: httpx.Response(201, json=remote()), file_platform=platform)


def test_local_creation_mounts_only_the_authenticated_owners_persistent_directory(tmp_path):
    from dataclasses import replace

    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(201, json=remote())

    backend = provider(handler, file_platform="local", file_root=str(tmp_path),
                       host_file_root="/data/shared/harness")
    alice = backend.create(replace(record(), user_id="alice"))
    bob = backend.create(replace(record(), user_id="bob"))
    mounts = [json.loads(json.loads(request.content)["metadata"]["host-mount"])
              for request in requests]
    assert mounts == [
        [{"hostPath": "/data/shared/harness/alice/default", "mountPath": "/session", "readOnly": False}],
        [{"hostPath": "/data/shared/harness/bob/default", "mountPath": "/session", "readOnly": False}],
    ]
    assert alice["_harness_workspace"]["key"] != bob["_harness_workspace"]["key"]
    for user_id, actual in (("alice", alice), ("bob", bob)):
        workspace = actual["_harness_workspace"]
        assert (tmp_path / user_id / "default" / ".harness-workspace").read_text().strip() == workspace["marker"]
        assert workspace["host_path"] == "/data/shared/harness/" + user_id + "/default"


def test_deleting_local_sandbox_preserves_its_persistent_files(tmp_path):
    def handler(request):
        return httpx.Response(204) if request.method == "DELETE" else httpx.Response(201, json=remote())

    backend = provider(handler, file_platform="local", file_root=str(tmp_path),
                       host_file_root="/data/shared/harness")
    actual = backend.create(record())
    saved = tmp_path / "owner" / "default" / "workspace" / "saved.txt"
    saved.write_text("persistent contents", encoding="utf-8")
    backend.kill(actual)
    assert saved.read_text(encoding="utf-8") == "persistent contents"
    replacement = backend.create(record())
    assert replacement["_harness_workspace"] == actual["_harness_workspace"]


@pytest.mark.parametrize("change", ["platform", "file_root", "host_file_root", "owner", "session"])
def test_existing_workspace_rejects_storage_or_owner_change(tmp_path, change):
    from dataclasses import replace
    from agent.errors import RecoverableToolError

    settings = {"file_platform": "local", "file_root": str(tmp_path / "original"),
                "host_file_root": "/data/shared/harness"}
    handler = lambda request: httpx.Response(201, json=remote())
    original = provider(handler, **settings)
    saved = replace(record(), remote=original.create(record()))
    provider(handler, **settings).validate_workspace(saved)
    if change == "platform":
        settings["file_platform"] = "sandbox"
    elif change == "file_root":
        settings["file_root"] = str(tmp_path / "replacement")
    elif change == "host_file_root":
        settings["host_file_root"] = "/data/shared/other"
    elif change == "session":
        saved = replace(saved, session_id="different-session")
    else:
        saved = replace(saved, user_id="different-owner")
    with pytest.raises(RecoverableToolError, match="configuration changed"):
        provider(handler, **settings).validate_workspace(saved)


def test_legacy_sandbox_reuses_default_storage_but_rejects_switch_to_local(tmp_path):
    from dataclasses import replace
    from agent.errors import RecoverableToolError

    handler = lambda request: httpx.Response(201, json=remote())
    saved = replace(record(), remote=remote())
    provider(handler).validate_workspace(saved)
    local = provider(handler, file_platform="local", file_root=str(tmp_path),
                     host_file_root="/data/shared/harness")
    with pytest.raises(RecoverableToolError, match="configuration changed"):
        local.validate_workspace(saved)
    assert not list(tmp_path.iterdir())


def test_local_execution_checks_mount_identity_before_dispatching_guest_user_code(tmp_path):
    requests = []

    def data_handler(request):
        requests.append(request)
        return httpx.Response(200, json={"type": "stdout", "text": "done"})

    backend = provider(execution_handler(data_handler), file_platform="local",
                       file_root=str(tmp_path), host_file_root="/data/shared/harness")
    actual = {**remote(), "_harness_workspace": backend.files.prepare("owner")}
    backend.execute(actual, "python", {"code": "print('guest-only')"}, 2)
    source = json.loads(requests[0].content)["code"]
    assert actual["_harness_workspace"]["marker"] in source
    assert source.index("Local workspace mount is unavailable") < source.index("exec(compile")
    assert "print('guest-only')" not in source


def test_local_execution_without_mount_identity_never_dispatches_guest_user_code(tmp_path):
    def unexpected(request):
        raise AssertionError("Guest execution must require the mounted workspace identity.")

    backend = provider(execution_handler(unexpected), file_platform="local", file_root=str(tmp_path),
                       host_file_root="/data/shared/harness")
    with pytest.raises(ValueError, match="workspace identity is missing"):
        backend.execute(remote(), "python", {"code": "pass"}, 2)

def test_binary_upload_uses_file_api_without_embedding_bytes_in_guest_code():
    requests = []
    binary = bytes(range(256)) * 512
    filename = "b" * 12 + ".png"

    def data_handler(request):
        requests.append(request)
        if request.url.path == "/files":
            assert request.content == binary
            assert request.headers["content-type"] == "application/octet-stream"
            assert request.url.params["path"].startswith("/tmp/harness-upload-")
            assert request.headers["e2b-traffic-access-token"] == "private-token"
            assert all(0 < value <= 2 for value in request.extensions["timeout"].values())
            return httpx.Response(200, json={})
        assert request.url.path == "/execute"
        assert len(request.content) < 10000
        return httpx.Response(200, json={"type": "stdout", "text": "saved"})

    backend = provider(execution_handler(data_handler))
    result = backend.execute(remote(), "upload_file", {"path": filename, "data": binary}, 2)
    assert result["error"] is None
    assert [request.url.path for request in requests] == ["/execute", "/files", "/execute"]
    published = json.loads(requests[-1].content)["code"]
    encoded = re.search(r"b64decode\('([^']+)'\)", published).group(1)
    payload = json.loads(base64.b64decode(encoded))
    assert payload["path"] == "upload/" + filename
    assert payload["size"] == len(binary)
    assert "data" not in payload


def test_failed_guest_mount_check_prevents_binary_upload():
    paths = []

    def data_handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"type": "error", "name": "ValueError", "value": "unavailable"})

    with pytest.raises(ValueError, match="attachment directory"):
        provider(execution_handler(data_handler)).execute(remote(), "upload_file", {"path": "a" * 12 + ".pdf", "data": b"pdf"}, 2)
    assert paths == ["/execute"]
