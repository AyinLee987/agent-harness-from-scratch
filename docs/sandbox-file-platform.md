# Sandbox file location

`SANDBOX_FILE_PLATFORM` selects where a conversation's sandbox files live. Code
execution remains inside CubeSandbox in both modes; this setting does not run
Python or shell commands directly on the application host.

| Setting | Behavior |
| --- | --- |
| `sandbox` (default) | `/session` belongs to the MicroVM's temporary disk. Destroying the sandbox removes its workspace. |
| `local` | A dedicated directory on the application host is mounted read-write at `/session`. Files survive sandbox destruction. |

This setting covers message attachments and files created or read through sandbox
tools. It does not relocate authentication databases, conversation storage, RAG
indexes, or files submitted to the separate `/api/ocr` endpoint.

## Environment variables

```dotenv
SANDBOX_FILE_PLATFORM=local
SANDBOX_FILE_ROOT=data/sandbox_files
# Optional: override the path as seen by the Cubelet host.
# CUBE_HOST_FILE_ROOT=/mnt/c/path/to/project/data/sandbox_files
```

- `SANDBOX_FILE_ROOT` defaults to `data/sandbox_files`. Relative paths are resolved
  from the repository root. Each authenticated account and conversation gets a distinct
  `<user_id>/<session_id>` subdirectory. The application chooses the user ID; tool callers
  cannot select another user's host directory.
- `CUBE_HOST_FILE_ROOT` is optional. On Windows, a normal drive path is translated
  to the corresponding WSL path, such as `C:\work\agent\data\sandbox_files` to
  `/mnt/c/work/agent/data/sandbox_files`. On Linux, the absolute local path is used
  by default. An override must refer to the **same storage**, as seen by the
  Cubelet node.
- `SANDBOX_FILE_PLATFORM=sandbox` does not use a host workspace mount.

Restart the application backend after changing its environment. `local` requires
the Cubelet host to see the directory; the setting does not transfer files to a
remote cluster. For a remote deployment, arrange shared storage at both roots
before using `local`.

## Session directory layout

The session ID is the conversation ID already used by the chat API. Each session
has its own MicroVM and these three directories:

```text
<SANDBOX_FILE_ROOT>/<user_id>/<session_id>/
|-- output/       # Final deliverables
|-- workspace/    # Scripts, intermediate files, extracted text
`-- upload/       # Original uploaded PDFs and images
```

The session root is mounted at `/session`. Python and shell commands start in
`/session/workspace`. File tools accept `workspace/...`, `output/...`, and
`upload/...` relative to `/session`; a bare filename resolves under `workspace`.
Agent prompts direct final deliverables to `output` and preserve upload originals.
These categories are conventions within the VM, not separate security boundaries.

The authenticated account determines `user_id`; clients and tools cannot override
it. Session IDs allow 1-128 ASCII letters, digits, underscores, and hyphens;
Windows reserved names are rejected. Standalone sandbox API calls without a
session ID use `default`. Existing SQLite reservations migrate to that default
session. Old `user-<user_id>` directories are preserved and are not automatically
moved into the new layout. Existing VMs with incompatible mounts must finish and
be explicitly deleted before the new layout is used.

`max_active` counts sessions across all users. With the current limit of 2, two
allocated sessions can exhaust capacity until deletion or idle expiry. Different
sessions do not share a lease; overlapping operations within one session return a
retryable busy response.

## Attachments sent with a message

In the playground, selecting files only queues them in browser memory. Clicking
Send submits text and queued files together as one `POST /api/stream` multipart
request. The accepted fields are `task`, `conversation_id`, repeated `files`, and
the optional `lesson_ids`, `lesson_scenario`, and `lesson_versions` fields used by
ordinary messages. The response uses the existing SSE protocol, with an initial
`attachments` event containing saved paths and extraction warnings. Text-only
messages continue to use `GET /api/stream`.

Supported formats are PDF, PNG, JPEG, and WebP. The server checks extension, MIME
type, and signature before saving any file. Each send allows up to 4 files,
20 MiB per file, and 40 MiB combined; body receipt times out after 60 seconds.
Multipart spools and processing concurrency are bounded. Login and the existing
`X-Requested-With: AgentPlayground` CSRF header are required.

Original files get server-generated names in `upload`. The existing PDF parser
or configured image OCR extracts text, with available text saved as
`workspace/<file-id>.extracted.txt` and provided separately as untrusted model
context. Image parsing uses the existing OCR settings, including the configured
OCR timeout in `config/agent.yaml`. Disabled or failed extraction produces an
explicit warning while retaining the original. Storage failures fail the request.
Extraction is bounded to 12,000 characters per file and 32,000 combined context
characters. Attachments are not automatically published to the RAG corpus.

Switching conversations or signing out clears unsent attachments. A failed send
keeps the queue for retry while the user remains in the same conversation. Upload
and model execution are not a database transaction: files already accepted can
remain after later execution fails, and a retry receives new file IDs.

## Windows backend with a WSL CubeSandbox node

In the current single-machine setup, a local file is visible in three places:

```text
Windows application host
  <repository>/data/sandbox_files/<user_id>/<session_id>/output/report.txt
            |
WSL Cubelet host
  /mnt/c/.../<repository>/data/sandbox_files/<user_id>/<session_id>/output/report.txt
            |
That conversation's MicroVM
  /session/output/report.txt
```

These are views of the same file, not copies synchronized at task completion.
Files written under `/session` by Python, shell, and sandbox file tools persist
on the host. Files written elsewhere in the guest remain temporary.

With `.env` set to `local`, run the project's normal startup helper:

```powershell
.\scripts\start_cubesandbox_wsl.ps1
```

It starts the existing WSL services, then runs `python -m app.sandbox_files_setup`
to allowlist only the configured file root. CubeMaster is restarted only when
that allowlist changes. To configure file storage on an already running stack,
run `python -m app.sandbox_files_setup` directly. Pass `-Python <python.exe>` to
the PowerShell helper if the project uses a Python installation outside PATH.

CubeSandbox restricts host mounts to an allowlist. Version 0.7.1 defaults to
`/data/shared/`. To enable the Windows directory, append only the dedicated
workspace root to `extra_conf.allowed_host_mount_prefixes` in
`/usr/local/services/cubetoolbox/CubeMaster/conf.yaml`:

```yaml
extra_conf:
  allowed_host_mount_prefixes:
    - /data/shared/
    - /mnt/c/path/to/project/data/sandbox_files/
```

Create the host root first, then run the supplied helper inside WSL. For example,
from PowerShell, replacing both paths with your repository location:

```powershell
New-Item -ItemType Directory -Force 'C:\path\to\project\data\sandbox_files'
wsl -d Ubuntu-24.04 -u root -- python3 /mnt/c/path/to/project/scripts/configure_cubesandbox_files_wsl.py --host-root /mnt/c/path/to/project/data/sandbox_files
```

The helper uses the node's installed PyYAML, rejects broad roots and symbolic-link
parents, takes a private backup before a change, and prints a JSON result with
`changed`. It preserves other configuration values and is safe to rerun. YAML
formatting and comments may be normalized. It does not restart services.
After a reported change, restart CubeMaster at a suitable time:

```powershell
wsl -d Ubuntu-24.04 -u root -- systemctl restart cube-sandbox-cubemaster.service
```

Do not allowlist an entire Windows drive, home directory, or repository. Only the
dedicated file root should be eligible, and each sandbox mounts only its own user/session
subdirectory. Keep Windows junctions and symbolic links out of these roots.

## Switching an existing session's mode or root

A running sandbox retains the mounts with which it was created. Changing an
environment variable does not remount it or migrate existing files.

1. Stop submitting work for the affected session and wait for the current operation
   to finish.
2. Export any needed files before deleting a sandbox that uses temporary storage.
3. Delete that session's sandbox with `DELETE /api/sandbox?session_id=<session_id>`.
4. Apply the new environment and restart the backend. Its next sandbox operation
   creates a new sandbox with the selected workspace.
5. Import any files you exported into the new workspace.

Local files remain in the old directory when switching back to `sandbox` or
changing roots. The application does not automatically migrate or delete them.

## Persistence and capacity

Host-mounted files survive idle reclamation, execution timeouts, and explicit
sandbox deletion. Persistence does not provide versioning: code inside the guest
can still modify or delete its own mounted files. Back up valuable outputs
separately.

The template's writable guest-disk limit does **not** limit a host mount. Files in
`local` mode consume space on the host volume, and this integration does not
implement per-user disk quotas. Apply host storage limits or monitoring before
opening the service to untrusted users. Windows-backed WSL mounts also have
different filesystem semantics and I/O costs from a native Linux filesystem.

The application's per-session sandbox lease serializes tool operations. It does not
lock files against a person or another host program editing the same directory.
Applications that need coordinated external edits should write to temporary files
and publish results with an atomic rename supported by the backing filesystem.

## CubeSandbox references

- [Persistent storage](https://docs.cubesandbox.com/guide/persistent-storage)
- [Pinned v0.7.1 host-path validation](https://github.com/TencentCloud/CubeSandbox/blob/31d911e430fdf8a8879bd062b8e78066c1a8e89d/CubeMaster/pkg/service/sandbox/hostdir_mount.go)
- [Pinned v0.7.1 host-directory mount lifecycle](https://github.com/TencentCloud/CubeSandbox/blob/31d911e430fdf8a8879bd062b8e78066c1a8e89d/Cubelet/storage/hostdir.go)

## Verified on the local deployment

On 2026-09-17, both `local` and `sandbox` passed `python -m app.sandbox_smoke`
against the installed WSL v0.7.1 service. Local mode additionally verified:

- Different users and different sessions of one user map to separate directories.
- PDF/image bytes transfer through the SDK without text encoding or corruption.
- Python-generated binary bytes are readable from the Windows host.
- Deleting and recreating a sandbox retains and remounts its files.
- A Windows-side edit is visible inside the same sandbox.
- Deadline-triggered VM deletion retains previously written files.

The smoke command owns disposable user IDs and removes only its known fixture
files after confirmed VM deletion. No application accounts or LLM calls are used.
The hidden `.harness-workspace` marker is reserved for checking the mount before
user code runs; do not edit or delete it. A missing mount fails before execution
instead of silently writing a temporary guest file.
