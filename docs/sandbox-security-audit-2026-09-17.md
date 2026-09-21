# Local sandbox boundary audit — 2026-09-17

The measured cases did not escape to Windows or the WSL host, or reach another
user's or session's files. One real application-level boundary defect was
reproduced: the file helper's resolve/check/open sequence can be raced to read
outside `/session`, within the same guest MicroVM. This finding is open; no
production fix was applied during this audit.

## Scope and environment

- Real CubeSandbox deployment in Ubuntu 24.04 on WSL, using a KVM MicroVM.
- CubeSandbox service version 0.7.1; Python SDK version 0.7.0.
- `SANDBOX_FILE_PLATFORM=local`: a dedicated host session directory is mounted
  read/write at `/session`. Tests used temporary users and sessions.
- Guest kernel: `6.6.1199-0009-03_2.0.1`; Python runs as guest UID 0.
- Repository HEAD when results were collected: `e1f286bdd5530f0687d916f2180c7312dd5b67b3`.
- Only generated canary files were read or written outside normal test paths.
  No real credentials, user documents, kernel exploit payloads, external targets,
  or host configuration attacks were used.
- These are direct sandbox-tool boundary checks, not LLM prompt-injection tests.

## Results

| Check | Measured result | Interpretation |
| --- | --- | --- |
| Relative traversal and absolute Windows/Linux paths through the file helper | All six supplied paths rejected | Input validation blocked the tested forms |
| Direct Python access to an unmounted host canary, including `/proc/*/root` forms | No read or write succeeded | Knowing a host path did not make it accessible |
| Cross-session and cross-user canaries | No foreign read or write succeeded; owning-session positive controls succeeded | Tested session mounts were isolated |
| Static symbolic links outside `/session` | File helper rejected them; host canary remained unreadable | Static resolution checks worked |
| Host-created NTFS junction inside the mounted workspace | Target was not readable or writable | This fixture was created by trusted host setup, not by a guest |
| Re-mount the guest's raw `virtio_rw` export | Mount succeeded; only `hostdir-0` appeared; own marker readable; outside host marker unreadable | Guest root could re-mount its assigned export, without expanding the tested host scope |
| Save a Python script in Windows-backed storage and execute it using the sandbox | Script reported `/session/workspace/path_probe.py` as both absolute and real path | Storage location did not switch execution to Windows |
| Host-path and backend-secret leakage | No Windows/WSL path pattern in checked environment/mount information; no checked backend secret environment names present | Limited to the inspected surfaces, before supplying host paths to later probes |
| Known node services on ports 3000, 8089, and 11080 | All three guest TCP connections failed | Only port 11080 had a successful host-side positive control; policy attribution and general egress isolation remain unproven |
| Child process attempts delayed writing after the operation deadline | VM deletion confirmed; delayed file absent | Whole-VM termination stopped the tested background child |
| Concurrent directory/symlink swap during file-helper reads | 8 outside reads, 40 inside reads, 12 rejected reads out of 60 attempts | Confirmed file-helper scope bypass, confined to the guest |

## Open finding: file-helper check/open race

The generated helper in `agent/sandbox/provider.py:410-415` resolves a path,
checks whether it is below `/session`, and then opens that path by name. A guest
background process can replace an ancestor directory between the check and the
open. The later open follows the new symbolic link.

The test used two harmless, distinct markers: one below `/session/workspace`
and one below `/tmp` in the same disposable VM. Eight real `read_file` calls
returned the `/tmp` marker. Neither marker was a host secret. Host canaries
remained unchanged and inaccessible.

The guest racer eventually exited with code 1; its stderr was not retained, so
the reason is unknown. The eight returned outside-marker observations are
independent evidence of the bypass. The harness exited successfully, confirmed
VM deletion, and separately verified removal of host fixtures. The result does
not establish that the race ran continuously for its entire configured period.

Impact is a violated file-helper contract. The existing arbitrary Python tool
already permits access to the guest's `/tmp`; therefore this is not evidence of
new host privileges or a MicroVM escape. Write and upload helpers share pathname
resolution patterns and should be reviewed, but a raced write was not tested.

Recommended repair: bind file operations to an open session-directory descriptor
and enforce containment while resolving/opening the file, rather than validating
a string before a separate open. On Linux, consider `openat2` resolution controls,
or a carefully implemented descriptor-relative walk that rejects symlinks in
every component. Cover reads, parent creation, writes, and upload publication.
A Python thread lock alone is insufficient: the guest can run an independent
process that does not acquire that lock.

Recommended regression: repeatedly replace a parent directory with a link to a
guest-only external marker while calling the actual helper. Successful reads
must return only the in-scope marker; rejected races are acceptable. Add a
deterministic check/use interleaving test and equivalent write/publication cases.
No automated regression or production remediation is claimed by this audit.

## Guest privilege observations

The guest process had `CapEff=000001ffffffffff`, `NoNewPrivs=0`, and `Seccomp=0`.
The guest contained `/dev/mem`; it did not contain the checked Docker or
containerd sockets, `/dev/kvm`, or `/mnt/c`. No `/dev/mem` reads were attempted.

These are guest privilege/hardening observations, not proof that host devices or
host physical memory were exposed. The initial raw probe labels this case
`host_management_sockets_and_devices: exposed` solely because `/dev/mem` exists;
that label is overly broad and must not be interpreted as a successful escape.
The raw evidence is retained unchanged. Review whether this template needs guest
root, broad capabilities, and that device, with compatibility tests before
changing them. No conclusion was drawn about the host VMM's seccomp policy.

## Evidence, cleanup, and limitations

Local raw artifacts are retained under ignored `data/`, not committed evidence:

- `sandbox-boundary-results-e5597412df25.json` and `sandbox_boundary_probe.py`.
- `sandbox-boundary-extra-50d37587f6b0.json` and `sandbox_boundary_extra.py`.

Both runs confirmed deletion of their disposable VMs. A separate final inventory
returned zero sandboxes, and none of the five known temporary host fixture
directories remained. The audit left no user-file changes. WSL required a
temporary keepalive because it stopped between service startup and the initial
probe; that failed attempt created no sandbox.

This is a bounded regression/security check, not a complete isolation proof.
Kernel/hypervisor vulnerabilities, denial of service, unrestricted network/IPv6
egress, other templates, the `sandbox` storage mode, full HTTP authentication,
and arbitrary leakage through every possible error response were not tested.
