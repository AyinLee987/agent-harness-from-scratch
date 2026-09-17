# Sandbox file location

`SANDBOX_FILE_PLATFORM` selects where a user's sandbox workspace lives. Code
execution remains inside CubeSandbox in both modes; this setting does not run
Python or shell commands directly on the application host.

| Setting | Behavior |
| --- | --- |
| `sandbox` (default) | `/workspace` belongs to the MicroVM's temporary disk. Destroying the sandbox removes its workspace. |
| `local` | A dedicated directory on the application host is mounted read-write at `/workspace`. Files survive sandbox destruction. |

This setting covers files created or read through sandbox tools. It does not
relocate authentication databases, conversation storage, RAG indexes, or the
separate OCR upload pipeline.

## Environment variables

```dotenv
SANDBOX_FILE_PLATFORM=local
SANDBOX_FILE_ROOT=data/sandbox_files
# Optional: override the path as seen by the Cubelet host.
# CUBE_HOST_FILE_ROOT=/mnt/c/path/to/project/data/sandbox_files
```

- `SANDBOX_FILE_ROOT` defaults to `data/sandbox_files`. Relative paths are resolved
  from the repository root. Each authenticated account gets a distinct
  `user-<user_id>` subdirectory. The application chooses the user ID; tool callers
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

## Windows backend with a WSL CubeSandbox node

In the current single-machine setup, a local file is visible in three places:

```text
Windows application host
  <repository>/data/sandbox_files/user-<user_id>/report.txt
            |
WSL Cubelet host
  /mnt/c/.../<repository>/data/sandbox_files/user-<user_id>/report.txt
            |
That user's MicroVM
  /workspace/report.txt
```

These are views of the same file, not copies synchronized at task completion.
Files written under `/workspace` by Python, shell, and sandbox file tools persist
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
dedicated file root should be eligible, and each sandbox mounts only its own user
subdirectory. Keep Windows junctions and symbolic links out of these roots.

## Switching an existing user's mode or root

A running sandbox retains the mounts with which it was created. Changing an
environment variable does not remount it or migrate existing files.

1. Stop submitting work for the affected user and wait for the current operation
   to finish.
2. Export any needed files before deleting a sandbox that uses temporary storage.
3. Delete the user's existing sandbox through the authenticated sandbox endpoint.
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

The application's per-user sandbox lease serializes tool operations. It does not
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

- Different users' same-named files map to separate Windows directories.
- Python-generated binary bytes are readable from the Windows host.
- Deleting and recreating a sandbox retains and remounts its files.
- A Windows-side edit is visible inside the same sandbox.
- Deadline-triggered VM deletion retains previously written files.

The smoke command owns disposable user IDs and removes only its known fixture
files after confirmed VM deletion. No application accounts or LLM calls are used.
The hidden `.harness-workspace` marker is reserved for checking the mount before
user code runs; do not edit or delete it. A missing mount fails before execution
instead of silently writing a temporary guest file.
