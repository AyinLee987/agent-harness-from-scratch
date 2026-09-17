"""Allow only the configured persistent workspace on a local CubeSandbox node."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from agent.sandbox.files import SandboxFiles


def _run(arguments: List[str]) -> str:
    result = subprocess.run(arguments, check=True, capture_output=True, text=True, timeout=60)
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", default="Ubuntu-24.04")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env", override=False)
    files = SandboxFiles(
        os.getenv("SANDBOX_FILE_PLATFORM", "sandbox"),
        str(root / os.getenv("SANDBOX_FILE_ROOT", "data/sandbox_files")),
        os.getenv("CUBE_HOST_FILE_ROOT") or None,
    )
    if files.file_platform == "sandbox":
        print("Sandbox files remain inside the VM; no host mount is configured.")
        return
    if os.name != "nt":
        raise SystemExit("This setup command targets Windows with WSL. Configure the Cube node allowlist directly on Linux.")
    files.file_root.mkdir(parents=True, exist_ok=True)
    command = ["wsl.exe", "-d", args.distribution, "-u", "root", "--"]
    script = _run(command + ["wslpath", "-u", str(root / "scripts" / "configure_cubesandbox_files_wsl.py")])
    result = json.loads(_run(command + ["python3", script, "--host-root", files.host_file_root]))
    if result["changed"]:
        _run(command + ["systemctl", "restart", "cube-sandbox-cubemaster.service"])
    _run(command + ["systemctl", "is-active", "--quiet", "cube-sandbox-cubemaster.service"])
    print("Local sandbox file storage is configured: " + str(files.file_root))


if __name__ == "__main__":
    main()
