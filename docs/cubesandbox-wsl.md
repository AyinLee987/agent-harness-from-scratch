# Verified CubeSandbox deployment in WSL

This runbook records the local deployment verified on 2026-09-17. It supplements
[the sandbox integration contract](cubesandbox.md) with this machine's actual
ports, storage, template, and startup procedure. The earlier
[local connection walkthrough](cubesandbox-local.md) describes a generic setup;
use the values below for this deployment.

## Deployment layout

The Windows harness connects to CubeSandbox v0.7.1 running directly in WSL 2
Ubuntu 24.04. Cube uses native Linux Docker and KVM to run its services and
MicroVMs. The Windows client remains pinned to `cubesandbox==0.7.0` in
`requirements-sandbox.txt`.

```text
Windows Python harness
  |-- 127.0.0.1:3000  -> WSL CubeAPI: VM lifecycle
  `-- 127.0.0.1:11080 -> WSL CubeProxy: guest code and files
                              `-- separate MicroVM per account and conversation
```

No QEMU development VM or PVM kernel was installed. This setup did not restart
WSL or change `%USERPROFILE%\.wslconfig`. It used the existing nested KVM support,
WSL kernel, and available memory.

| Item | Installed value |
| --- | --- |
| WSL distribution | `Ubuntu-24.04` |
| Cube release | `v0.7.1` |
| Service installation | `/usr/local/services/cubetoolbox` |
| Installation working files | `/root/cubesandbox-setup` |
| API from Windows | `http://127.0.0.1:3000` |
| HTTP proxy from Windows | `127.0.0.1:11080` |
| Sandbox virtual domain | `cube.app` |
| Ready template | `tpl-6fce634e218e46438cf5082c` |
| Template resources | 2 vCPU, 1024 MiB RAM, 1 GiB writable layer |
| Harness allocation limit | `sandbox.max_active: 2` |

The SDK routes a virtual hostname such as `49999-<sandbox-id>.cube.app` to the
configured proxy IP and port while retaining the HTTP Host header. Windows does
not need a DNS entry for every sandbox. API connectivity alone does not prove
that the proxy or guest execution works.

## Storage and service dependencies

Cubelet data is on an XFS filesystem with reflink support, mounted at
`/data/cubelet`. Its backing file is:

```text
/var/lib/cubelet-loop/cubelet.img
```

The image has a 100 GiB virtual size and is sparse: it consumes host storage as
blocks are written. The image is dedicated to this deployment; the WSL root
filesystem was not reformatted. These persistent mount entries were added to
`/etc/fstab`:

```fstab
/var/lib/cubelet-loop/cubelet.img /data/cubelet xfs loop,nofail 0 0
bpffs /sys/fs/bpf bpf defaults 0 0
```

The BPF filesystem is required by Cube's network components. Cubelet must use
the mounted XFS filesystem, not an unmounted directory on the WSL ext4 root.
Check the current state inside Ubuntu with:

```bash
findmnt /data/cubelet
findmnt /sys/fs/bpf
ls -l /dev/kvm
systemctl is-active docker
```

The active `cube-sandbox-control.target` systemd group includes the compute
components in this single-node deployment. `cube-sandbox-compute.target` is
installed but inactive; that target being inactive alone does not indicate a
failed compute service. Application data, control-plane services, and templates
belong to this local WSL installation. Deleting the backing image would delete
its Cubelet data.

## Template and network settings

The verified code-interpreter image is pinned by digest:

```text
cube-sandbox-cn.tencentcloudcr.com/cube-sandbox/sandbox-code@sha256:467494c38f3c335e42d590e23d5cbb00dc15c2627c9da4f7e7f3bd9f4ec18c5e
```

The template exposes ports 49999 and 49983 and probes port 49999. It was created
with explicit CPU and memory settings that fit the harness's allocation checks:

```bash
cubemastercli tpl create-from-image \
  --image cube-sandbox-cn.tencentcloudcr.com/cube-sandbox/sandbox-code@sha256:467494c38f3c335e42d590e23d5cbb00dc15c2627c9da4f7e7f3bd9f4ec18c5e \
  --writable-layer-size 1G \
  --expose-port 49999 --expose-port 49983 --probe 49999 \
  --cpu 2000 --memory 1024 \
  --with-cube-ca=false
```

This command is a rebuild reference, not a required startup step. Recreating a
template produces a new template ID, which must be saved in the private `.env`
after its build reaches `READY`.

`--with-cube-ca=false` skips injecting Cube's optional CA for layer-7 TLS inspection;
that optional interception component was not deployed here. The application's
layer-3 outbound restrictions remain enabled:

```yaml
sandbox:
  max_active: 2
  max_cpu_count: 2
  max_memory_mb: 1024
  allow_internet_access: false
```

The adapter still requests private sandbox ingress and denies outbound IPv4 and
IPv6 traffic. The smoke test verifies execution, separate workspaces, and timeout
cleanup; it is not a comprehensive network-policy audit.

## Local-only CubeMaster compatibility adjustment

CubeMaster's management listener remains on `127.0.0.1:8089`. Two local
adjustments keep this listener private while accommodating upstream assumptions:

1. The lifecycle-manager startup guard allows an explicit loopback CubeMaster
   URL only when the container uses host networking. Other configurations retain
   the guard. The original script is backed up at
   `/root/cubesandbox-setup/up-cube-lifecycle-manager.sh.original`.
2. Official artifact URL validation rejects loopback URLs. The local
   `cube-local-master-route.service` supplies a narrow IPv4 NAT `OUTPUT` rule for
   this WSL instance's own address on port 8089, routing those local connections
   to `127.0.0.1:8089`. It does not add a `PREROUTING` rule or change CubeMaster to
   listen on an external interface.

WSL's IP address can change when the distribution restarts. Use the startup
helper below to refresh the address-dependent configuration and route. A future
Cube release may change the relevant startup scripts or validation behavior;
review these local adjustments when upgrading instead of removing the upstream
guard globally.

## Start and connect from Windows

From the repository directory in PowerShell, use:

```powershell
.\scripts\start_cubesandbox_wsl.ps1
```

The wrapper invokes `/root/cubesandbox-setup/start-local.sh` in `Ubuntu-24.04`.
The Linux helper prepares the local service environment and refreshes the WSL
address-dependent routing. It is specific to this installation, not a generic
CubeSandbox installer.

The harness's private `.env` already contains the verified connection settings:

```dotenv
ENABLE_SANDBOX=1
CUBE_API_URL=http://127.0.0.1:3000
CUBE_PROXY_NODE_IP=127.0.0.1
CUBE_PROXY_PORT_HTTP=11080
CUBE_TEMPLATE_ID=tpl-6fce634e218e46438cf5082c
```

The API credential is deliberately omitted from this document. Keep the existing
`CUBE_API_KEY` in the private project `.env`; do not clear it or copy it into
committed documentation. Service-side credentials are kept in
`/usr/local/services/cubetoolbox/.one-click.env`. Backups of the pre-setup project
configuration are stored under `/root/cubesandbox-setup`.

Use the same Windows Python environment as the harness:

```powershell
python -m pip install -r requirements-sandbox.txt
python -m app.sandbox_smoke
```

Restart the harness backend through its usual startup procedure after changing
its environment configuration. The existing signed-in account determines
ownership; the model cannot choose another user's sandbox. Login alone does not
allocate a MicroVM. The first attachment send or sandbox tool call in a conversation creates it.

## What was verified

On 2026-09-17, `python -m app.sandbox_smoke` ran from Windows against this actual
WSL deployment and returned:

```json
{"account_isolation": "passed", "session_isolation": "passed", "binary_upload": "passed", "deadline_cleanup": "passed", "file_platform": "local", "host_file_persistence": "passed"}
```

The original account-isolation smoke passed both before and after stopping and
restarting the full CubeSandbox stack. The updated smoke also passed with the
new session directory layout in both `local` and `sandbox` file modes. It creates
disposable MicroVMs for distinct owners and conversations, verifies binary
attachment transfer and separate files, runs an infinite Python loop under a
two-second deadline, and cleans up its test workspaces. Local mode also checks
Windows-visible files and persistence after VM recreation. It made no LLM API
calls and did not create application login accounts. The startup helper was
also executed successfully against the running installation, including its
service checks and lifecycle-manager startup.

This establishes a working Windows-to-WSL code execution path and the tested
isolation/cleanup behavior. It does not establish maximum production
concurrency, isolation against hostile kernel exploits, or success after a full
Windows/WSL reboot. Persistent mounts and startup configuration were prepared,
but no full Windows/WSL reboot was performed. The helper's branch for a changed
WSL IP address was not exercised during verification.

## Diagnose startup problems

From Windows, test both service ports:

```powershell
Test-NetConnection 127.0.0.1 -Port 3000
Test-NetConnection 127.0.0.1 -Port 11080
```

Inside Ubuntu, inspect the relevant services and installation log:

```bash
sudo systemctl --failed
sudo systemctl status cube-sandbox-control.target cube-sandbox-cubelet.service
sudo systemctl status cube-local-master-route.service
sudo journalctl -u cube-sandbox-cubelet.service -n 80 --no-pager
sudo journalctl -u cube-sandbox-cube-api.service -n 80 --no-pager
sudo tail -n 80 /root/cubesandbox-setup/install.log
```

A missing XFS mount, failed network/BPF component, stale WSL-address route, or
stopped proxy can prevent execution even when CubeAPI responds. Inspect logs
locally and redact credentials before sharing them. Keep template construction
errors separate from execution errors: the application expects an existing
`READY` template and will not repair a failed template build.

## Persistent application-host files

The private harness `.env` now selects `SANDBOX_FILE_PLATFORM=local`; the code and
example default remain `sandbox` for existing deployments. The startup wrapper
also configures the dedicated Windows `data/sandbox_files` root in CubeMaster's
host-mount allowlist, preserving other settings. Each conversation receives only its own
`<user_id>/<session_id>` directory at `/session`, containing `output`, `workspace`,
and `upload`. Commands start in `/session/workspace`. See [file placement and verified
persistence checks](sandbox-file-platform.md) for switching modes and limits.
