# Connect the Windows harness to a local CubeSandbox service

The harness already supplies the account-bound adapter and tools. Deployment has
two parts: CubeSandbox services in Linux, and the Python harness connecting from
Windows. Installing `requirements-sandbox.txt` installs the client dependency; it
does not deploy the service. This generic guide was checked against upstream
documentation on 2026-09-13. The local WSL installation passed a real cluster
test on 2026-09-17; use the [verified WSL runbook](cubesandbox-wsl.md) for its
actual ports, template, startup procedure, and verification limits. A separate
deployment still requires its own live cluster test.

## 1. Prepare WSL Linux

Inside the Linux distribution, inspect the deployment prerequisites:

```bash
ls -l /dev/kvm
docker info
getconf GNU_LIBC_VERSION
findmnt -T /data/cubelet
df -h /data/cubelet
```

If `/data/cubelet` does not exist yet, its last two checks will fail until the
storage is prepared. Cube requires usable KVM, a running Docker daemon, and root
access for installation. Its current bare-metal guide specifies at least 8 GB
RAM and 50 GB free disk. On a WSL distribution with usable `/dev/kvm`, follow
[bare-metal deployment](https://docs.cubesandbox.com/guide/bare-metal-deploy);
there is no need to add a QEMU development VM or install PVM first.

The Ubuntu/WSL path also needs glibc 2.31 or newer and XFS with reflink at
`/data/cubelet`. Check these before running the installer. See the upstream
[system requirements](https://docs.cubesandbox.com/guide/quickstart).

For an ext4-based WSL development environment, the maintainers document an XFS
loopback image as a testing option. Use the
[XFS setup FAQ](https://github.com/TencentCloud/CubeSandbox/issues/311) to prepare
a new image and mount it at `/data/cubelet`; formatting an existing data volume
is not required. The mount must also be available after WSL restarts.

Install the Linux service using the official bare-metal guide after these
checks. Keep its management API and proxy reachable from the harness machine.

## 2. Build a matching template once

In the installed Linux environment, create a code-interpreter template:

```bash
cubemastercli tpl create-from-image \
  --image cube-sandbox-cn.tencentcloudcr.com/cube-sandbox/sandbox-code:latest \
  --writable-layer-size 1G \
  --expose-port 49999 --expose-port 49983 --probe 49999 \
  --cpu 2000 --memory 1024

cubemastercli tpl watch --job-id <returned-job-id>
cubemastercli tpl info <returned-template-id> --json
```

Wait for `READY` and save the actual template ID. The
[template guide](https://docs.cubesandbox.com/guide/tutorials/template-from-image)
describes creation and inspection. The
[upstream CLI](https://github.com/TencentCloud/CubeSandbox/blob/master/CubeMaster/cmd/cubemastercli/commands/cubebox/template.go)
uses millicores for `--cpu` and MiB for the memory allocation. These values match
this repository's 2-vCPU/1024-MiB ceilings; the CLI's default memory value is
larger, so set it explicitly. The harness validates actual allocation and does
not resize the template.

## 3. Connect this project

In the Windows project environment:

```powershell
python -m pip install -r requirements-sandbox.txt
```

For a local service whose API and proxy are both reachable through Windows
localhost, add the following to the project's private `.env`:

```dotenv
ENABLE_SANDBOX=1
SANDBOX_DB_PATH=data/sandboxes.sqlite
CUBE_API_URL=http://127.0.0.1:3000
CUBE_TEMPLATE_ID=<actual-ready-template-id>
CUBE_PROXY_NODE_IP=127.0.0.1
CUBE_PROXY_PORT_HTTP=80
```

The API address controls VM lifecycle; the proxy address carries Python, shell,
and file operations. Test both from Windows:

```powershell
Test-NetConnection 127.0.0.1 -Port 3000
Test-NetConnection 127.0.0.1 -Port 80
```

If localhost forwarding is unavailable, use the reachable WSL host address for
both settings. Confirm the actual listener ports instead of assuming that an
open API port proves guest execution works. This direct WSL example does not use
the forwarded ports of Cube's separate QEMU development-environment guide.

Set `CUBE_API_KEY` privately if cluster authentication is enabled; do not invent a
cloud key for an unauthenticated local deployment. Keep application authentication
enabled. Existing administrator-created accounts can be reused. Restart the
backend after changing `.env`.

## 4. Validate and use it

```powershell
python -m app.sandbox_smoke
```

The smoke command creates two disposable workspaces, checks account-like file
isolation and timeout cleanup, then deletes its test workspaces. A successful
test is the point at which the real cluster integration can be called verified.

After login, ask the Agent to use `sandbox_python` to calculate a value and write
a file. The first tool call allocates that account's VM; later calls reuse it.
Another account gets another VM. You do not manually start one VM per user.

The current workspace is ephemeral. Idle expiry, timeout, or cancellation may
delete it, so recovered Agent checkpoints cannot guarantee recovery of guest
files or Python variables. See [the integration contract](cubesandbox.md) for
quotas, APIs, cleanup, and private-network transport configuration.
