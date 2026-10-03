# Accounts, tenant isolation, and sandbox design

Account authentication and application-level data isolation are implemented.
CubeSandbox execution is implemented behind `ENABLE_SANDBOX=1`; see
[setup, execution tools, deadlines, and validation](cubesandbox.md).
Docker/WASM remain alternative future backends.

## Administrator setup

From the repository root, using the same Python environment and `.env` as the server:

```powershell
python -m app.users alice
python -m app.users bob
```

Each command prompts twice without echoing the password. There are no default
accounts, password command-line arguments, or public administrative endpoints.
Access to this command and the database is controlled by host filesystem access;
this version does not implement an application administrator role. A duplicate
username fails atomically. Passwords must contain 12–128 characters, at most 512
UTF-8 bytes. Usernames are case-insensitive ASCII, 3–32 characters, starting with
a letter/digit and otherwise allowing letters, digits, `_`, and `-`.

`AUTH_DB_PATH` defaults to `data/auth.sqlite`. Relative paths are resolved from
the process working directory; run the server and provisioning command from the
same repository root, or configure one absolute path for both. Accounts and
unexpired sessions survive server restarts. Account creation also works while
the server is running. No real account is created by the automated tests.

The checked-in `config/agent.yaml` currently enables self-registration:

```yaml
auth:
  enabled: true
  allow_registration: true
  session_seconds: 43200
  max_parallel_hashes: 2
  cookie_secure: false
```

Users can create an account on the sign-in page while this setting is true.
Administrator-only provisioning is available by setting
`auth.allow_registration: false` and restarting the backend. If the YAML key or
file is absent, the code fallback is also `false`. Refresh the root page after
configuration edits. `cookie_secure: false` supports local HTTP; HTTPS
automatically gets Secure cookies. For HTTPS behind a reverse proxy, explicitly
enable `cookie_secure` and
configure trusted proxy handling so the application sees the original scheme
and host. The UI/API must share an origin. Do not expose password login over
plain HTTP on a public network. `enabled: false` explicitly restores the legacy
single-user behavior and is unsuitable for a shared deployment.

## HTTP contract

| Method and path | Behavior |
| --- | --- |
| `GET /api/auth/config` | Public enabled/registration flags only |
| `POST /api/auth/login` | JSON username/password; sets session cookie; returns public user ID/name |
| `POST /api/auth/logout` | Revokes the current session and clears its cookie |
| `GET /api/auth/me` | Returns the authenticated public user or 401 |
| `POST /api/auth/register` | Creates an account when self-registration is enabled; returns 403 when disabled |

Mutation requests require `X-Requested-With: AgentPlayground`, including login,
logout, GET-based `/api/stream`, and conversation-title generation. Login accepts
only `{"username": "alice", "password": "..."}` as JSON, limited to 4 KiB and a
10-second body-read deadline. Invalid input is reported without echoing submitted
credentials. Clients retain the `agent_session` cookie rather than expecting a
Bearer token in the JSON response. Cookies are HttpOnly, SameSite=Strict, scoped
to `/`, and expire after the configured absolute lifetime. Logout does not
cancel an already-admitted run or delete saved work. Expiry/revocation prevents
future requests; it does not interrupt an in-progress stream.

All `/api/` routes except health and the public authentication routes require
authentication. API documentation also requires it. Private responses are
marked `Cache-Control: no-store`. Cross-origin API requests are rejected. The
browser additionally sends `X-Account-ID` to detect an account switch between
tabs; it is only a consistency check, never an authentication credential.
Account changes clear the active view and discard late responses. Conversation
metadata remains in browser storage under separate user-ID keys, so accounts
are not a privacy boundary against someone who controls the same browser profile
or the host machine. Use separate browser profiles for that threat model.

## Persistence and concurrency

`agent/auth.py` separates `AuthStore`, `InMemoryAuthStore`, `SQLiteAuthStore`, and
`AuthService`. SQLite stores users, hashed session tokens, rate buckets, and
resource ownership. Random salts and versioned scrypt hashes protect passwords;
raw passwords and session tokens are not stored in the database. The scrypt
parameters are N=2^17, r=8, p=1, matching an
[OWASP recommended configuration](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html).

- The username UNIQUE constraint resolves simultaneous account creation, rather
  than relying on a check-then-insert sequence.
- WAL, a five-second SQLite busy timeout, short transactions, and a connection
  RLock protect concurrent access. `BEGIN IMMEDIATE` makes rate-limit admission
  and session pruning/insertion atomic even across separate SQLite connections.
- At most five live sessions are retained per account. Login has global
  200/minute, client-IP 30/minute, and username 10/five-minute fixed-window limits.
  They count admitted attempts, including successful logins. Stored IP/name
  bucket identifiers are hashed. `X-Forwarded-For` is not independently trusted.
- Password hashing happens outside database locks and the event loop. Admission
  is bounded before executor submission; default two concurrent hashes per
  process. A disconnected client does not free the slot until hashing actually
  returns. Each hash uses approximately 128 MiB, so budget workers accordingly.
- Saturation returns 429; account-storage lock contention returns 503. SQL-level
  constraints and transactions, not a Python lock alone, enforce shared state.

This makes account storage suitable for a single-machine first version. The
rest of the agent still has process-local runtime state and gateway limits;
this change does not make multi-process agent execution fully distributed.
Same-conversation concurrent turns are not serialized by this patch. For a
multi-host service, replace the AuthStore with PostgreSQL and use shared quota
and lease storage where needed. Do not share a SQLite file across network hosts.
Password reset, account disabling, MFA, and per-user model/OCR spending quotas
are not implemented in this version.

## User isolation implemented now

The server derives identity from the session, never from a model-provided
`user_id`. A request ContextVar remains bound through SSE and thread offload;
Worker memory/tool handles capture the identity before later thread execution.

| Resource | Ownership boundary |
| --- | --- |
| Conversation | `user:<user_id>:<sha256(external_conversation_id)>` storage key |
| Long-term memory | `subject_id=user:<user_id>` for tools, hooks, reads, confirmations, and conflict review |
| Jobs | Captured runner prefixes run identity; get/await/cancel verify ownership |
| Suspended run | Durable owner record checked before reading or resuming a checkpoint |
| Shared medical RAG | Authenticated read access; publication restricted to the local ingestion CLI |

Preexisting unowned conversations, memories, and checkpoints remain on disk but
are not automatically assigned to the first account. Migration requires an
explicit owner mapping. Losing the auth database also loses account identities
and checkpoint ownership, so back it up consistently with application data.

Authenticated runtimes only copy calculator
and datetime from the global tool registry. Scoped memory, read-only RAG,
operator-installed Skills, and delegation remain available when configured.
Shared-host file/CLI, MCP, and dynamic tool-discovery capabilities are excluded
from authenticated Leader/Worker registries. In particular, the Generalist has
all tools allowed for that user, not all host tools. Operators must keep Skills
and the shared corpus free of private account-specific data. Uploaded OCR images
use the configured parsing service; authentication does not make it a local OCR
sandbox or change where that service processes content. When CubeSandbox is
configured, account-bound Python, shell, and file tools execute in the user's
remote workspace and are added separately to the Leader/analyst/generalist.

## Earlier design: an alternative Docker provider

The initial proposal considered Docker because the existing
Python, filesystem, CLI, and binary dependency ecosystem maps naturally to Linux
containers. Wasmtime/WASI is useful later for small capability-limited plugins;
it is not a drop-in host for arbitrary Python packages or OS commands. CubeSandbox
was selected for the implemented version. The following remains a design for
an optional future Docker backend, not a description of current behavior. See
[Docker security](https://docs.docker.com/engine/security/) and
[Wasmtime security](https://docs.wasmtime.dev/security.html).

Separate persistent user storage from transient execution:

1. Give each immutable user ID a dedicated workspace volume. Logging in creates
   a session, not a new workspace or always-running container.
2. Start a short-lived container lazily when a task needs execution, mount only
   that user's workspace, and destroy the container after completion/idle expiry.
   Retain the volume. Initially serialize writable executions per workspace;
   later add per-run scratch areas and explicit artifact publication.
3. Add a `SandboxProvider` interface with acquire/execute/cancel/release methods.
   The server supplies the authenticated principal and remaining deadline.
   Tool schemas must never accept an arbitrary mount path, Docker options, or
   another user's identity from the model.
4. Record sandbox state (`CREATING`, `READY`, `BUSY`, `FAILED`, `DELETING`) and a
   lease/fencing token in durable storage. Claim ownership atomically before
   creating a container. Use a stable server-generated resource label and
   idempotent reconciliation so concurrent first requests or retries cannot
   attach to a different tenant or create duplicate active workspaces.
5. Route file/CLI tools through this provider. Trusted backend RAG and scoped
   memory can remain host services. Treat MCP servers individually: an MCP
   transport does not itself provide tenant isolation.
6. Make timeout/cancellation terminate the container and its process tree,
   wait for exit, then release the execution slot. Bound returned output and
   enforce per-user concurrency, storage, CPU, memory, and process quotas.
   A reconciler cleans abandoned containers without deleting active workspaces.

Run containers as non-root with all capabilities dropped, no-new-privileges,
read-only root filesystem, bounded tmpfs, default seccomp, and network disabled
initially. Never mount the Docker socket, authentication database, repository
`.env`, or other users' paths. Required outbound traffic should go through a
controlled broker. Apply explicit
[resource limits](https://docs.docker.com/engine/containers/resource_constraints/);
on Linux consider [rootless mode](https://docs.docker.com/engine/security/rootless/).
Docker Desktop can supply Linux containers on this Windows development machine.
Containers still share a kernel; stronger isolation for hostile public code may
require gVisor or a microVM backend behind the same interface.

## Validation

`tests/test_auth.py` exercises hashing, persistence, uniqueness races, session
caps, atomic quotas, and immutable ownership with memory and SQLite stores.
`tests/test_server_auth.py` exercises real ASGI cookies, CSRF, tenant boundaries,
SSE/thread identity, cancellation capacity, Jobs, and Worker tool scoping.
`tests/test_users_cli.py` checks administrator provisioning and closed defaults.
Playground tests cover per-user browser keys and rejected late account responses.
Browser smoke checks use a separate mock-only server and disposable in-memory
accounts, without calling paid model APIs or creating production accounts.
