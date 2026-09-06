"""Contain a tool and its descendants so a deadline can release real resources.

The parent owns the operating-system container. The child waits for that
container before invoking user code, which closes the spawn/attach race.
"""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import signal
from typing import Any, Optional

import cloudpickle


def _run_tool(
    payload: bytes, job_id: str, cancel_event: Any, connection: Any, start_event: Any,
    max_result_bytes: int, preserve_exceptions: bool = False,
) -> None:
    from .runner import JobCancelled, JobContext, _accepts_job_context

    try:
        if os.name != "nt":
            os.setsid()
        start_event.wait()
        tool, arguments = cloudpickle.loads(payload)
        connection.send(("ready", ""))
        if _accepts_job_context(tool):
            context = JobContext(
                job_id, cancel_event,
                lambda progress: connection.send(("heartbeat", str(progress)[:500])),
            )
            result = tool.run(**arguments, job_context=context)
        else:
            result = tool.run(**arguments)
        result = str(result)
        if len(result) > max_result_bytes or len(result.encode("utf-8")) > max_result_bytes:
            connection.send(("error", "Tool result exceeded max_result_bytes."))
        else:
            connection.send(("result", result))
    except JobCancelled as exc:
        if preserve_exceptions:
            _send_exception(connection, exc)
        else:
            connection.send(("cancelled", "cancelled"))
    except BaseException as exc:
        if preserve_exceptions:
            _send_exception(connection, exc)
        else:
            connection.send(("error", f"{type(exc).__name__}: {str(exc)[:1000]}"))
    finally:
        connection.close()


def _send_exception(connection: Any, exc: BaseException) -> None:
    """Preserve the classified exception without rerunning a custom constructor."""

    try:
        payload = cloudpickle.dumps((type(exc), exc.args, exc.__dict__))
        connection.send(("exception", payload))
    except Exception:
        connection.send(("error", "Could not serialize the tool exception."))


class _WindowsJob:
    """Kill the contained process tree when its parent-owned handle closes."""

    def __init__(self, pid: int) -> None:
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self._kernel = kernel
        self._handle = kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        process_handle = None
        try:
            limits = ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = 0x00002000
            if not kernel.SetInformationJobObject(
                self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            process_handle = kernel.OpenProcess(0x0100 | 0x0001, False, pid)
            if not process_handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if not kernel.AssignProcessToJobObject(self._handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise
        finally:
            if process_handle:
                kernel.CloseHandle(process_handle)

    def close(self) -> None:
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


class IsolatedToolExecution:
    """One spawned invocation with bounded, parent-owned cleanup."""

    def __init__(
        self, payload: bytes, job_id: str, max_result_bytes: int,
        *, preserve_exceptions: bool = False,
    ) -> None:
        context = multiprocessing.get_context("spawn")
        self.connection, child_connection = context.Pipe(duplex=False)
        self.cancel_event = context.Event()
        # spawn returns before the child rebuilds its POSIX semaphores. Keep
        # the gate alive so parent finalizers cannot unlink it during startup.
        self._start_event = context.Event()
        self.process = context.Process(
            target=_run_tool,
            args=(payload, job_id, self.cancel_event, child_connection, self._start_event,
                  max_result_bytes, preserve_exceptions),
            name=f"job-{job_id}",
        )
        self._windows_job: Optional[_WindowsJob] = None
        try:
            self.process.start()
            if os.name == "nt":
                self._windows_job = _WindowsJob(self.process.pid)
            self._start_event.set()
        except BaseException:
            self.close()
            raise
        finally:
            child_connection.close()

    def close(
        self, *, grace_seconds: float = 0.1, reap_timeout_seconds: float = 2.0,
    ) -> None:
        """Reap the invocation and terminate descendants even after success."""

        process = self.process
        if process.pid is None:
            self.connection.close()
            return
        self.cancel_event.set()
        # A short grace period lets cooperative cancellation release resources.
        # Hard termination follows regardless of whether tool code cooperates.
        process.join(timeout=grace_seconds)
        if self._windows_job is not None:
            self._windows_job.close()
            self._windows_job = None
        elif os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.is_alive():
            process.kill()
        if os.name != "nt":
            # setsid may race an immediate startup cancellation. Retry after
            # killing the leader, while its unreaped PID cannot be reused.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.join(timeout=reap_timeout_seconds)
        if process.is_alive():
            raise RuntimeError(f"Could not terminate job process {process.pid}.")
        self.connection.close()
        process.close()
