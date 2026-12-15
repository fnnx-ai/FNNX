# client.py
import atexit
import itertools
import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from typing import Any

_EXIT_GRACE_S = 2.0
_EXIT_GRACE_CHECKS = 20


class StdIOClient:
    def __init__(self, server_cmd: list[str]):
        self.proc = subprocess.Popen(
            server_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line-buffered
        )

        self._pid = os.getpid()
        # Reentrant: garbage collection can run close() in a thread that holds it.
        self._inflight_lock = threading.RLock()
        self._inflight: dict[int, queue.Queue] = {}
        # SimpleQueue: close() can run from __del__, where Queue could deadlock.
        self._outbox: queue.SimpleQueue[tuple[int, str] | None] = queue.SimpleQueue()
        self._id_counter = itertools.count(1)
        self._closed = False
        self._stopped = False
        self._reader_busy = False
        self._replies_read = 0

        self._stderr_buf: deque[str] = deque(maxlen=200)

        def _stderr_reader():
            if self.proc.stderr is None:
                raise ValueError("self.proc.stderr is None")
            for line in self.proc.stderr:
                self._stderr_buf.append(line.rstrip())

        self._stderr_thr = threading.Thread(target=_stderr_reader, daemon=True)
        self._stderr_thr.start()

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        threading.Thread(target=self._write_loop, daemon=True).start()

        self._watcher = threading.Thread(target=self._watch_exit, daemon=True)
        self._watcher.start()

        atexit.register(self.close)

    def _read_loop(self):
        if not self.proc.stdout:
            raise ValueError("self.proc.stdout is None")
        try:
            for line in self.proc.stdout:
                # print(f"DEBUG: got line: {line!r}", flush=True)
                self._reader_busy = True
                self._handle_line(line)
                self._reader_busy = False
        finally:
            self._stop_requests()

    def _handle_line(self, line: str) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return

        rid = msg.get("id", None)
        type_ = msg.get("type", None)
        if type_ != "fnnx_stdio_response" or rid is None:
            return

        self._deliver(rid, msg)
        self._replies_read += 1

    def _deliver(self, rid: int, msg: dict[str, Any] | None) -> None:
        with self._inflight_lock:
            q = self._inflight.pop(rid, None)
        if q is not None:
            q.put(msg)

    def _write_loop(self) -> None:
        stdin = self.proc.stdin
        if not stdin:
            raise ValueError("self.proc.stdin is None")
        while (item := self._outbox.get()) is not None and not self._closed:
            rid, line = item
            try:
                stdin.write(line)
                stdin.flush()
            except (OSError, ValueError):
                self._deliver(rid, None)
        try:
            stdin.close()
        except OSError:
            pass

    def _watch_exit(self) -> None:
        self.proc.wait()
        # Bounded: a child forked by the worker can outlive it and keep the pipes open.
        # The limit restarts while the reader still works on replies left in the pipe.
        deadline = time.monotonic() + _EXIT_GRACE_S
        idle_checks = 0
        while self._reader.is_alive() and idle_checks < _EXIT_GRACE_CHECKS:
            replies_read = self._replies_read
            self._reader.join(timeout=_EXIT_GRACE_S / _EXIT_GRACE_CHECKS)
            active = self._reader_busy or self._replies_read != replies_read
            idle_checks = 0 if active else idle_checks + 1
        self._stderr_thr.join(timeout=max(0.0, deadline - time.monotonic()))
        self._stop_requests()

    def _stop_requests(self) -> None:
        with self._inflight_lock:
            self._stopped = True
            waiters = list(self._inflight.values())
            self._inflight.clear()
        for q in waiters:
            q.put(None)

    def _ensure_alive(self):
        if self.proc.poll() is not None:
            raise self._stopped_error()

    def _stopped_error(self) -> RuntimeError:
        if self._closed:
            return RuntimeError("Client is closed")
        self._watcher.join(timeout=_EXIT_GRACE_S)
        code = self.proc.returncode
        outcome = (
            "closed its pipes without exiting"
            if code is None
            else f"exited with code {code}"
        )
        err = "\n".join(self._stderr_buf) or "<no stderr>"
        return RuntimeError(f"Server process {outcome}.\n--- server stderr ---\n{err}")

    def request(self, handler, body, timeout=None):
        # A forked process has none of the threads, and may inherit locks in use.
        if os.getpid() != self._pid:
            raise RuntimeError("Client cannot be used after a fork")
        if self._closed:
            raise RuntimeError("Client is closed")
        if not isinstance(body, dict):
            raise TypeError("body must be a dict")

        self._ensure_alive()  # fail fast if server already died

        rid = next(self._id_counter)
        waitq: queue.Queue = queue.Queue(maxsize=1)
        with self._inflight_lock:
            stopped = self._stopped
            if not stopped:
                self._inflight[rid] = waitq
        if stopped:
            raise self._stopped_error()

        envelope = {"id": rid, "handler": handler, "body": body}
        line = json.dumps(envelope, allow_nan=False) + "\n"
        self._outbox.put((rid, line))

        try:
            response_envelope = (
                waitq.get(timeout=timeout) if timeout is not None else waitq.get()
            )
        except queue.Empty:
            with self._inflight_lock:
                self._inflight.pop(rid, None)
            raise TimeoutError(f"Timed out waiting for response to id={rid}")

        if response_envelope is None:
            raise self._stopped_error()

        if response_envelope.get("status") == "error":
            raise RuntimeError(
                "The server returned the following error: "
                + response_envelope.get("error"),
            )

        return response_envelope.get("body", None)

    def close(self):
        if self._closed or os.getpid() != self._pid:
            return
        self._closed = True
        self._stop_requests()
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
        except Exception:
            pass
        # The writer closes stdin: closing it here would block on a stuck write.
        self._outbox.put(None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
