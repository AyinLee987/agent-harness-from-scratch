# Tenant-owned CubeSandbox workspaces

The HTTP server and Agent tools can now run code in an existing CubeSandbox
cluster. The application creates one workspace per authenticated account and conversation
on first use. Different accounts and conversations receive different MicroVMs;
operations for one session reject overlapping work with a retryable response.
Logging in does not allocate a VM.

## Configure a cluster

For this repository's Windows/WSL installation verified on 2026-09-17, use the
[verified WSL runbook](cubesandbox-wsl.md). The
[local connection walkthrough](cubesandbox-local.md) covers a generic setup.

```powershell
python -m pip install -r requirements-sandbox.txt
```

Set the following in the server's private `.env`, then restart the backend:

```dotenv
ENABLE_SANDBOX=1
SANDBOX_DB_PATH=data/sandboxes.sqlite
CUBE_API_URL=https://your-control-plane.example
CUBE_TEMPLATE_ID=your-python-template
CUBE_API_KEY=your-server-side-key
CUBE_PROXY_NODE_IP=your-private-proxy-address
CUBE_PROXY_PORT_HTTP=80
```

Use an existing Linux Cube cluster and a template with Python, Jupyter/envd,
`/bin/bash`, and permission to create a writable `/session` directory. Installing the SDK on Windows does not
install the MicroVM service. Follow the [Cube deployment instructions](https://docs.cubesandbox.com/guide/quickstart)
and [SDK configuration](https://docs.cubesandbox.com/guide/tutorials/sdk/python.html).
The pinned SDK sends guest execution to an HTTP proxy; keep that path on a
trusted private network or protected tunnel. Configure Cube's authentication
callback and firewall; the default Cube deployment does not authenticate API
requests. Expose the harness to users, not its Cube management endpoints.

Account authentication must remain enabled. Create accounts with
`python -m app.users USERNAME`. Guest environments never receive the harness's
model API keys. In local file mode, a guest mounts only its own session directory. Direct host CLI/file/MCP tools remain
excluded from authenticated tool inventories; new `sandbox_*` tools are the
explicit remote execution path.

`config/agent.yaml` contains the limits:

```yaml
sandbox:
  max_active: 2
  execution_seconds: 60
  idle_seconds: 900
  request_timeout_seconds: 5
  max_cpu_count: 2
  max_memory_mb: 1024
  max_input_bytes: 65536
  max_output_bytes: 65536
  allow_internet_access: false
```

`max_active` counts all allocated, creating, and stopping workspaces sharing the
SQLite database. It is not a per-process semaphore. Busy workspaces return a
retryable error instead of creating an unbounded wait queue. Each user/session pair can hold
one workspace and execute one operation at a time. Two allocated conversations
consume the current global limit of two, even when they belong to the same user. The CPU and memory
settings validate the template's actual allocation before code is sent. Cube's
current create API inherits these resources from the template; these settings
do not resize it. Configure disk space in the template/cluster. Internet access
is denied by default with IPv4/IPv6 egress rules, and public sandbox traffic is
disabled. The private traffic token stays in server-side storage.

## Agent tools and API

The Leader, analyst, and generalist receive these tools after authentication:

| Tool | Input | Effect |
| --- | --- | --- |
| `sandbox_python` | `code` | Execute Python; variables and files survive later operations |
| `sandbox_shell` | `command` | Execute a Linux shell command in the VM |
| `sandbox_read_file` | relative `path` | Return bounded UTF-8 contents |
| `sandbox_write_file` | relative `path`, `content` | Write a bounded UTF-8 file |

All tools capture the authenticated account and conversation before dispatching
a Worker. The
model never chooses an owner or remote sandbox ID. File helpers check both
relative paths and resolved guest paths. Arbitrary Python/shell can access the
rest of its own VM; the three `/session` subdirectories are conventions, not
extra security boundaries inside that VM. Commands start in `/session/workspace`.
File helpers accept `workspace/`, `upload/`, or `output/` paths relative to
`/session`; bare filenames refer to `workspace`.

The existing login cookie and `X-Requested-With: AgentPlayground` header apply:

| Endpoint | Behavior |
| --- | --- |
| `GET /api/sandbox?session_id=<id>` | This account/session's local ID/state/expiry, or no workspace |
| `POST /api/sandbox/execute` | Execute an operation for this account and the body's `session_id` |
| `DELETE /api/sandbox?session_id=<id>` | Destroy this account/session's workspace; report pending cleanup honestly |

Example request body:

```json
{"session_id":"conversation-123","operation":"python","arguments":{"code":"print(sum([12, 18, 30]))"}}
```

The sandbox API uses `default` when `session_id` is omitted. Chat requests use
their `conversation_id`. Other operations are `shell`, `read_file`, and `write_file`, with the same
argument names as the tools. Extra fields such as `user_id` are rejected.
The response includes stdout, stderr, result text, a guest error if present,
and the local sandbox ID. Remote access tokens and management URLs are omitted.
Guest exceptions are observations the Agent can correct. Infrastructure errors
do not echo provider bodies or credentials.

## Deadline and recovery

The operation deadline includes provisioning, reconnecting, and execution, and
is capped by the Worker's remaining deadline. Timeout, cancellation, and
transport/output failures request deletion of the whole VM, including guest
child processes. Merely closing an HTTP stream is not considered termination.
Confirmed deletion (or 404/410) releases capacity; failed deletion leaves a
`stopping` reservation and the background reaper retries. Cleanup can extend
past the execution deadline by bounded control-plane I/O time.

SQLite uses WAL, short `BEGIN IMMEDIATE` transactions, and lease comparisons.
Late completions cannot turn a stopping workspace back into idle or overwrite
a replacement workspace. A server restart reuses idle records and reconciles
expired operation leases. Explicit remote create rejections release their
reservation. A timeout or ambiguous create response is not retried: the reaper
looks up that creation's `harness_slot` and `harness_owner` metadata and deletes
any matching VM. If the provider never returns a matching VM, the uncertain
reservation intentionally remains charged. An operator must investigate the
cluster and repair that record after confirming no late creation remains.

In `sandbox` file mode, workspace storage is ephemeral: idle expiry (15 minutes
by default), explicit deletion, errors, or timeouts can destroy it. In `local`
mode, the mounted session files survive these events. Idle workspaces may survive a
harness restart while Cube still has them. There is no durable volume backup,
cross-host SQLite coordination, shared workspace, or per-user model billing in
this version. A successfully launched guest background process can live until
workspace cleanup; resource allocation still bounds its CPU/RAM. Do not place
permanent user documents only in this workspace.

## Verification

Automated tests use reference providers and mocked Cube transport. They check
cross-account API access, concurrent SQLite reservations, late-create cleanup,
failed-kill accounting, protocol fields, private tokens, output caps, and
deadline propagation. These tests do not prove a particular cluster's kernel,
network, or resource enforcement.

After configuring a real cluster, run:

```powershell
python -m app.sandbox_smoke
```

This creates two disposable workspaces, verifies separate files, times out an
infinite Python loop, and deletes only its own test workspaces. It does not
provision application accounts. A successful output is required before claiming
that the real Cube deployment was verified.

## File storage modes

See [sandbox file placement](sandbox-file-platform.md) for `SANDBOX_FILE_PLATFORM=local`
and `sandbox`, per-account/session directories, message uploads, WSL setup, and safe mode switching.
