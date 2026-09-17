"""Keep vendor transport and guest execution outside tenant ownership policy."""

from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Protocol

import httpx

from ..errors import RecoverableToolError
from .files import SandboxFiles
from .store import SandboxRecord


class SandboxCreationRejected(ValueError):
    """The control plane rejected creation before a VM could be allocated."""


class SandboxProvider(Protocol):
    def validate_workspace(self, record: SandboxRecord) -> None: ...
    def create(self, record: SandboxRecord) -> Dict[str, Any]: ...
    def execute(self, remote: Dict[str, Any], operation: str, payload: Dict[str, Any],
                timeout: float) -> Dict[str, Any]: ...
    def kill(self, remote: Dict[str, Any]) -> None: ...
    def find(self, record: SandboxRecord) -> List[Dict[str, Any]]: ...


class InMemorySandboxProvider:
    """A non-executing reference backend: tests never evaluate guest code locally."""

    def __init__(self) -> None:
        self.sandboxes: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def validate_workspace(self, record: SandboxRecord) -> None:
        pass

    def create(self, record: SandboxRecord) -> Dict[str, Any]:
        with self._lock:
            remote = {"sandboxID": uuid.uuid4().hex[:12], "metadata": {
                "harness_slot": record.sandbox_id, "harness_owner": record.user_id,
                "harness_session": record.session_id}, "files": {}}
            self.sandboxes[remote["sandboxID"]] = remote
            return {key: value for key, value in remote.items() if key != "files"}

    def execute(self, remote: Dict[str, Any], operation: str, payload: Dict[str, Any],
                timeout: float) -> Dict[str, Any]:
        with self._lock:
            item = self.sandboxes[remote["sandboxID"]]
            path = payload.get("path", "")
            if operation == "upload_file":
                item["files"]["upload/" + path] = payload["data"]
                output = "File uploaded."
            elif operation == "write_file":
                path = path if path.split("/", 1)[0] in {"upload", "output", "workspace"} else "workspace/" + path
                item["files"][path] = payload["content"]
                output = "File written."
            elif operation == "read_file":
                path = path if path.split("/", 1)[0] in {"upload", "output", "workspace"} else "workspace/" + path
                output = item["files"].get(path, "")
                if isinstance(output, bytes):
                    output = output.decode("utf-8", errors="replace")
            else:
                output = "Reference sandbox: execution is disabled."
            return {"stdout": output, "stderr": "", "text": "", "error": None}

    def kill(self, remote: Dict[str, Any]) -> None:
        with self._lock:
            self.sandboxes.pop(remote["sandboxID"], None)

    def find(self, record: SandboxRecord) -> List[Dict[str, Any]]:
        with self._lock:
            return [{key: value for key, value in item.items() if key != "files"}
                    for item in self.sandboxes.values()
                    if item["metadata"]["harness_slot"] == record.sandbox_id
                    and item["metadata"]["harness_owner"] == record.user_id
                    and item["metadata"].get("harness_session", "default") == record.session_id]


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("CubeSandbox request exceeded its total deadline.")
    return remaining


class _LimitedStream(httpx.SyncByteStream):
    def __init__(self, source: httpx.SyncByteStream, maximum: int, deadline: float) -> None:
        self.source = source
        self.maximum = maximum
        self.deadline = deadline

    def __iter__(self):
        count = 0
        source = iter(self.source)
        while True:
            _remaining(self.deadline)
            try:
                chunk = next(source)
            except StopIteration:
                return
            _remaining(self.deadline)
            count += len(chunk)
            if count > self.maximum:
                raise ValueError("Sandbox output exceeded the transport limit.")
            yield chunk

    def close(self) -> None:
        self.source.close()


class _CubeDataTransport(httpx.BaseTransport):
    """Preserve request timeouts when routing a virtual host to CubeProxy's IP.

    The pinned SDK's IPOverrideTransport drops extensions while copying the
    request, including httpx timeout settings. This adapter keeps them intact.
    Stream deadlines also stop an endless sequence of small output events;
    an in-progress socket read remains bounded by its inactivity timeout.
    """

    def __init__(self, source: httpx.BaseTransport, *, proxy_ip: Optional[str],
                 proxy_port: int, deadline: float, maximum: int) -> None:
        self.source = source
        self.proxy_ip = proxy_ip
        self.proxy_port = proxy_port
        self.deadline = deadline
        self.maximum = maximum

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        remaining = _remaining(self.deadline)
        request.extensions["timeout"] = {
            field: min(value, remaining) if value is not None else remaining
            for field, value in request.extensions.get("timeout", {}).items()
        }
        if self.proxy_ip:
            request.headers["Host"] = request.url.host
            request.url = request.url.copy_with(host=self.proxy_ip, port=self.proxy_port)
        response = self.source.handle_request(request)
        response.stream = _LimitedStream(response.stream, self.maximum, self.deadline)
        return response

    def close(self) -> None:
        self.source.close()


class CubeSandboxProvider:
    """Cube 0.7 adapter with bounded control-plane requests and output streams.

    The SDK's create/connect/kill methods omit an HTTP timeout in 0.7.0. Those
    REST operations use a bounded client here; the SDK handles guest execution
    and event parsing. CPU/memory ceilings validate the template's allocation:
    CubeAPI 0.7 does not accept per-create resource overrides. Pinning the SDK
    makes its small data-client seam explicit.
    """

    def __init__(self, *, api_url: str, template_id: str, api_key: Optional[str] = None,
                 proxy_node_ip: Optional[str] = None, proxy_port: int = 80,
                 sandbox_domain: str = "cube.app", request_timeout: float = 5,
                 idle_seconds: int = 900, cpu_count: int = 2, memory_mb: int = 1024,
                 allow_internet_access: bool = False, max_output_bytes: int = 65536,
                 transport: Optional[httpx.BaseTransport] = None,
                 file_platform: str = "sandbox", file_root: str = "data/sandbox_files",
                 host_file_root: Optional[str] = None) -> None:
        from cubesandbox import Config

        if not api_url or not template_id:
            raise ValueError("CubeSandbox requires CUBE_API_URL and CUBE_TEMPLATE_ID.")
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("CubeSandbox request timeout must be finite and positive.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
               for value in (idle_seconds, cpu_count, memory_mb, max_output_bytes)):
            raise ValueError("CubeSandbox resource and output limits must be positive integers.")
        url = httpx.URL(api_url)
        if url.scheme not in {"http", "https"} or not url.host or url.username or url.password:
            raise ValueError("CUBE_API_URL must be an HTTP(S) URL without embedded credentials.")
        self.config = Config(api_url=api_url, template_id=template_id, api_key=api_key,
                             proxy_node_ip=proxy_node_ip, proxy_port=proxy_port,
                             sandbox_domain=sandbox_domain, request_timeout=request_timeout)
        self.idle_seconds = idle_seconds
        self.cpu_count = cpu_count
        self.memory_mb = memory_mb
        self.allow_internet_access = allow_internet_access
        self.max_output_bytes = max_output_bytes
        self._transport = transport
        self.files = SandboxFiles(file_platform, file_root, host_file_root)

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None,
                 missing_ok: bool = False, timeout: Optional[float] = None) -> Any:
        duration = min(self.config.request_timeout, timeout) if timeout is not None else self.config.request_timeout
        deadline = time.monotonic() + duration
        headers = {"Accept-Encoding": "identity"}
        if self.config.api_key:
            headers["X-API-Key"] = self.config.api_key
        with httpx.Client(timeout=_remaining(deadline), headers=headers,
                          transport=self._transport, follow_redirects=False, trust_env=False) as client:
            with client.stream(method, self.config.api_url + path, json=payload) as response:
                _remaining(deadline)
                if missing_ok and response.status_code in {404, 410}:
                    return None
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("CubeSandbox responses must use identity content encoding.")
                content = bytearray()
                for block in response.iter_bytes():
                    _remaining(deadline)
                    content.extend(block)
                    if len(content) > 2_000_000:
                        raise ValueError("CubeSandbox control response is too large.")
                _remaining(deadline)
                return json.loads(content) if content else None

    @staticmethod
    def _remote_id(remote: Dict[str, Any]) -> str:
        value = remote.get("sandboxID", "") if isinstance(remote, dict) else None
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
            raise ValueError("CubeSandbox returned an invalid sandbox identifier.")
        return value

    def validate_workspace(self, record: SandboxRecord) -> None:
        if not record.remote:
            return
        saved = record.remote.get("_harness_workspace")
        expected = self.files.signature(record.user_id, record.session_id) if self.files.file_platform == "local" else None
        actual = saved.get("key") if isinstance(saved, dict) else None
        if actual != expected:
            raise RecoverableToolError(
                "Sandbox file storage configuration changed. Restore the previous setting to "
                "export any needed files, then delete the old sandbox before switching storage."
            )

    def create(self, record: SandboxRecord) -> Dict[str, Any]:
        workspace = None
        metadata = {"harness_slot": record.sandbox_id, "harness_owner": record.user_id,
                    "harness_session": record.session_id}
        if self.files.file_platform == "local":
            try:
                workspace = self.files.prepare(record.user_id, record.session_id)
            except (OSError, ValueError) as exc:
                raise SandboxCreationRejected("Local sandbox workspace could not be prepared.") from exc
            metadata["host-mount"] = json.dumps([
                {"hostPath": workspace["host_path"], "mountPath": "/session", "readOnly": False},
            ])
        network: Dict[str, Any] = {"allowPublicTraffic": False}
        if not self.allow_internet_access:
            network["denyOut"] = ["0.0.0.0/0", "::/0"]
        try:
            remote = self._request("POST", "/sandboxes", {
                "templateID": self.config.template_id, "timeout": self.idle_seconds,
                "metadata": metadata,
                "allow_internet_access": self.allow_internet_access, "network": network,
                "lifecycle": {"onTimeout": "kill", "autoResume": False},
            })
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {400, 401, 403, 404, 422, 429}:
                raise SandboxCreationRejected(
                    f"CubeSandbox rejected creation (HTTP {exc.response.status_code})."
                ) from exc
            raise
        self._remote_id(remote)
        # Persist the storage identity with the lease; switches must not erase an old workspace.
        if workspace is not None:
            remote["_harness_workspace"] = workspace
        # Validate allocation in execute, after the manager persists the remote ID.
        return remote

    def execute(self, remote: Dict[str, Any], operation: str, payload: Dict[str, Any],
                timeout: float) -> Dict[str, Any]:
        from cubesandbox import Sandbox

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("CubeSandbox execution timeout must be finite and positive.")
        deadline = time.monotonic() + timeout
        sandbox_id = self._remote_id(remote)
        connected = self._request("POST", "/sandboxes/" + sandbox_id + "/connect", {},
                                  timeout=_remaining(deadline))
        if self._remote_id(connected) != sandbox_id:
            raise ValueError("CubeSandbox connected to an unexpected sandbox identifier.")
        data = {**remote, **connected}
        if not data.get("trafficAccessToken"):
            data["trafficAccessToken"] = remote.get("trafficAccessToken")
        info = self._request("GET", "/sandboxes/" + sandbox_id, timeout=_remaining(deadline))
        cpu = info.get("cpuMilli")
        if cpu is None:
            whole_cpu = info.get("cpuCount")
            cpu = whole_cpu * 1000 if isinstance(whole_cpu, (int, float)) and not isinstance(whole_cpu, bool) else None
        memory = info.get("memoryMB", 0)
        if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or not 0 < cpu <= self.cpu_count * 1000:
            raise ValueError("CubeSandbox CPU allocation is missing or exceeds the configured ceiling.")
        if isinstance(memory, bool) or not isinstance(memory, (int, float)) or not 0 < memory <= self.memory_mb:
            raise ValueError("CubeSandbox memory allocation is missing or exceeds the configured ceiling.")
        if not data.get("trafficAccessToken"):
            raise ValueError("CubeSandbox did not provide a private traffic access token.")
        sandbox = Sandbox(data, self.config)
        try:
            def bound_response(response: httpx.Response) -> None:
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("CubeSandbox responses must use identity content encoding.")

            headers = {"e2b-traffic-access-token": data["trafficAccessToken"], "Accept-Encoding": "identity"}
            if self.config.api_key:
                headers["X-API-Key"] = self.config.api_key
            sandbox._client = httpx.Client(
                transport=_CubeDataTransport(
                    self._transport or httpx.HTTPTransport(), proxy_ip=self.config.proxy_node_ip,
                    proxy_port=self.config.proxy_port, deadline=deadline,
                    maximum=self.max_output_bytes * 8 + 65536,
                ), follow_redirects=False, trust_env=False, headers=headers,
                event_hooks={"response": [bound_response]},
            )
            marker = None
            if self.files.file_platform == "local":
                workspace = remote.get("_harness_workspace")
                if not isinstance(workspace, dict) or not workspace.get("marker"):
                    raise ValueError("Local sandbox workspace identity is missing.")
                marker = workspace["marker"]
            if operation == "upload_file":
                temporary = "/tmp/harness-upload-" + uuid.uuid4().hex
                prepared = sandbox.run_code(_guest_code("prepare_upload", {}, self.max_output_bytes, marker),
                                            timeout=_remaining(deadline))
                if prepared.error is not None:
                    raise ValueError("Sandbox attachment directory is unavailable.")
                # Binary data uses envd's file API; it never enters code, prompts, or tool logs.
                sandbox.files.write(temporary, payload["data"])
                _remaining(deadline)
                operation = "publish_upload"
                payload = {"path": "upload/" + payload["path"], "temporary": temporary,
                           "size": len(payload["data"])}
            result = sandbox.run_code(_guest_code(operation, payload, self.max_output_bytes, marker),
                                      timeout=_remaining(deadline))
            _remaining(deadline)
            error = result.error
            output = {"stdout": "".join(result.logs.stdout), "stderr": "".join(result.logs.stderr),
                      "text": result.text or "", "error": None if error is None else {
                          "name": error.name, "value": error.value}}
            if len(json.dumps(output, ensure_ascii=False).encode("utf-8")) > self.max_output_bytes:
                raise ValueError("Sandbox output exceeded the configured limit.")
            return output
        finally:
            if sandbox._client is not None:
                sandbox._client.close()
            sandbox._session.close()

    def kill(self, remote: Dict[str, Any]) -> None:
        self._request("DELETE", "/sandboxes/" + self._remote_id(remote), missing_ok=True)

    def find(self, record: SandboxRecord) -> List[Dict[str, Any]]:
        rows = self._request("GET", "/sandboxes")
        if not isinstance(rows, list):
            raise ValueError("CubeSandbox returned an invalid inventory.")
        matched = []
        for row in rows:
            metadata = row.get("metadata") if isinstance(row, dict) else None
            if isinstance(metadata, dict) and metadata.get("harness_slot") == record.sandbox_id \
                    and metadata.get("harness_owner") == record.user_id \
                    and metadata.get("harness_session", "default") == record.session_id:
                self._remote_id(row)
                matched.append(row)
        return matched


def _guest_code(operation: str, payload: Dict[str, Any], maximum: int,
                workspace_marker: Optional[str] = None) -> str:
    """Encode user content as data; this source is executed only inside the VM."""
    data = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    prefix = (
        "import base64 as _hb, json as _hj, pathlib as _hp, os as _ho\n"
        "_hr = _hp.Path('/session'); _hr.mkdir(exist_ok=True)\n"
        "if _hr.is_symlink(): raise ValueError('Session directory must not be a symbolic link')\n"
        f"_hd = _hj.loads(_hb.b64decode('{data}'))\n"
    )
    if workspace_marker is not None:
        prefix += (
            f"_hm = {workspace_marker!r}\n"
            "if not (_hr / '.harness-workspace').is_file() or (_hr / '.harness-workspace').read_text(encoding='ascii').strip() != _hm:\n"
            "    raise RuntimeError('Local workspace mount is unavailable; user code was not executed.')\n"
        )
    prefix += (
        "for _hn in ('output', 'workspace', 'upload'):\n"
        "    _hpdir = _hr / _hn\n"
        "    if _hpdir.is_symlink(): raise ValueError('Session directories must not be symbolic links')\n"
        "    _hpdir.mkdir(exist_ok=True)\n"
        "_hw = _hr / 'workspace'; _ho.chdir(_hw)\n"
    )
    if operation == "prepare_upload":
        return prefix
    if operation == "python":
        return prefix + "exec(compile(_hd['code'], '<sandbox>', 'exec'), globals())\n"
    if operation == "shell":
        return prefix + (
            "import subprocess as _hs\n"
            "_hproc = _hs.Popen(['/bin/bash', '-c', _hd['command']], stdout=_hs.PIPE, stderr=_hs.STDOUT)\n"
            f"_hout = _hproc.stdout.read({maximum + 1})\n"
            f"if len(_hout) > {maximum}:\n"
            "    _hproc.kill()\n"
            "    raise RuntimeError('Command output limit exceeded')\n"
            "print(_hout.decode('utf-8', 'replace'), end='')\n"
            "_hexit = _hproc.wait()\n"
            "if _hexit: raise RuntimeError('Command exited with status ' + str(_hexit))\n"
        )
    prefix += (
        "_hrel = _hp.PurePosixPath(_hd['path'])\n"
        "_hbase = _hr if _hrel.parts[0] in ('upload', 'output', 'workspace') else _hw\n"
        "_hf = (_hbase / _hrel).resolve()\n"
        "if _hr == _hf or _hr not in _hf.parents: raise ValueError('Path escapes session')\n"
    )
    if operation == "read_file":
        return prefix + (
            f"with _hf.open('rb') as _hs: _hout = _hs.read({maximum + 1})\n"
            f"if len(_hout) > {maximum}: raise ValueError('File is too large')\n"
            "print(_hout.decode('utf-8'), end='')\n"
        )
    if operation == "publish_upload":
        return prefix + (
            "import stat as _hst\n"
            "_hsource = _hp.Path(_hd['temporary'])\n"
            "_hinfo = _hsource.lstat()\n"
            "if not _hst.S_ISREG(_hinfo.st_mode) or _hinfo.st_size != _hd['size']:\n"
            "    raise ValueError('Uploaded file size or type changed')\n"
            "_htmp = _hf.parent / (_hsource.name + '.part')\n"
            "try:\n"
            "    with _hsource.open('rb') as _hin, _htmp.open('xb') as _hout:\n"
            "        _hleft = _hd['size']\n"
            "        while _hleft:\n"
            "            _hblock = _hin.read(min(_hleft, 65536))\n"
            "            if not _hblock: raise ValueError('Upload was truncated')\n"
            "            _hout.write(_hblock); _hleft -= len(_hblock)\n"
            "        if _hin.read(1): raise ValueError('Upload grew during publication')\n"
            "        _hout.flush(); _ho.fsync(_hout.fileno())\n"
            "    _ho.link(_htmp, _hf)\n"
            "finally:\n"
            "    _htmp.unlink(missing_ok=True); _hsource.unlink(missing_ok=True)\n"
            "print('File uploaded.')\n"
        )
    if operation != "write_file":
        raise ValueError("Unsupported sandbox operation.")
    return prefix + "_hf.parent.mkdir(parents=True, exist_ok=True)\n_hf.write_text(_hd['content'], encoding='utf-8')\nprint('File written.')\n"
