from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class ExecResult:
    command: str
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False

    @property
    def combined_output(self) -> str:
        if self.stdout and self.stderr:
            return f"{self.stdout}\n{self.stderr}"
        return self.stdout or self.stderr


class Sandbox(Protocol):
    """Minimal constrained execution interface for SWE actions and test verification."""

    image_digest: str
    workdir: Path

    def execute(self, command: str, *, timeout_seconds: float = 120.0) -> ExecResult: ...


class LocalSubprocessSandbox:
    """Local isolated working-directory sandbox (works on Windows/Linux without Docker).

    NOTE: Does NOT isolate OS/system-level state outside workdir; used for W1 conformance
    testing and local lightweight dev. For untrusted repos / official SWE-bench evaluation,
    use DockerContainerSandbox on a Linux/Docker host.
    """

    def __init__(self, workdir: str | Path, *, image_digest: str = "local-python") -> None:
        self.workdir = Path(workdir).resolve()
        self.image_digest = image_digest

    def execute(self, command: str, *, timeout_seconds: float = 120.0) -> ExecResult:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
            return ExecResult(
                command=command,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_seconds=round(time.perf_counter() - t0, 4),
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecResult(
                command=command,
                returncode=-1,
                stdout=out,
                stderr=f"{err}\n[TIMEOUT after {timeout_seconds}s]".strip(),
                duration_seconds=round(time.perf_counter() - t0, 4),
                timed_out=True,
            )


class DockerContainerSandbox:
    """Constrained Docker container sandbox (network-disabled, CPU/memory capped, fixed digest).

    Mounts a restored isolated branch workspace into /testbed so forked branches never interfere.
    """

    def __init__(
        self,
        workdir: str | Path,
        *,
        image: str,
        image_digest: str | None = None,
        cpus: str = "2",
        memory: str = "4g",
        network_disabled: bool = True,
    ) -> None:
        if shutil.which("docker") is None:
            raise RuntimeError(
                "Docker CLI is not installed on this machine. "
                "Install Docker Desktop (recommend storing images on D:) or run on a Linux Docker host."
            )
        self.workdir = Path(workdir).resolve()
        self.image = image
        self.cpus = cpus
        self.memory = memory
        self.network_disabled = network_disabled
        self.image_digest = image_digest or self._inspect_image_digest(image)

    @staticmethod
    def _inspect_image_digest(image: str) -> str:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return f"unresolved:{image}"
        return proc.stdout.strip()

    def execute(self, command: str, *, timeout_seconds: float = 120.0) -> ExecResult:
        cmd = [
            "docker",
            "run",
            "--rm",
            f"--cpus={self.cpus}",
            f"--memory={self.memory}",
            "-v",
            f"{self.workdir}:/testbed",
            "-w",
            "/testbed",
        ]
        if self.network_disabled:
            cmd.append("--network=none")
        cmd.extend([self.image, "bash", "-lc", command])

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
            return ExecResult(
                command=command,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_seconds=round(time.perf_counter() - t0, 4),
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return ExecResult(
                command=command,
                returncode=-1,
                stdout=out,
                stderr=f"{err}\n[DOCKER TIMEOUT after {timeout_seconds}s]".strip(),
                duration_seconds=round(time.perf_counter() - t0, 4),
                timed_out=True,
            )
