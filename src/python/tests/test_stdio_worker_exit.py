import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, cast
from unittest.mock import patch

from fnnx.device import DeviceMap
from fnnx.envs.base import BaseEnvManager
from fnnx.extras.builder import PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON
from fnnx.handlers.stdio import StdIOHandler, StdIOHandlerConfig
from fnnx.handlers.stdio.client import StdIOClient

_HANG_GUARD_S = 30.0

_EXIT_AFTER_REQUESTS = """
import sys
for _ in range({count}):
    sys.stdin.readline()
print("root cause", file=sys.stderr)
sys.exit(4)
"""

_NEVER_READ = "import time; time.sleep(60)"

_LEAD_PROCESS_GROUP = "import os; os.setpgid(0, 0)"

_FORK_AND_DIE = f"""
{_LEAD_PROCESS_GROUP}
import signal
import sys
import time

line = sys.stdin.readline()
if os.fork() == 0:
    time.sleep(60)
    os._exit(0)
print("root cause", file=sys.stderr, flush=True)
if "answer" in line:
    print('{{"id": 1, "type": "fnnx_stdio_response", "body": "answered"}}', flush=True)
os.kill(os.getpid(), signal.SIGKILL)
"""

_ANSWER_TWO_REQUESTS_LATE = """
import json
import sys

ids = [json.loads(sys.stdin.readline())["id"] for _ in range(2)]
for rid in ids:
    response = {"id": rid, "type": "fnnx_stdio_response", "body": {"answer_to": rid}}
    print(json.dumps(response), flush=True)
sys.stdin.read()
"""

_ANSWER_TWO_REQUESTS_AND_EXIT = """
import json
import os
import sys

ids = [json.loads(sys.stdin.readline())["id"] for _ in range(2)]
replies = [
    json.dumps({"id": rid, "type": "fnnx_stdio_response", "body": {"answer_to": rid}})
    for rid in ids
]
os.write(1, "".join(reply + chr(10) for reply in replies).encode())
"""

_ANSWER_EVERY_REQUEST = """
import json
import sys

for line in sys.stdin:
    response = {"id": json.loads(line)["id"], "type": "fnnx_stdio_response", "body": "ok"}
    print(json.dumps(response), flush=True)
"""

_FORKING_HOST = """
import atexit
import os
import signal
import sys

from fnnx.handlers.stdio.client import StdIOClient

child_action, worker = sys.argv[1:]
client = StdIOClient([sys.executable, "-u", "-c", worker])
client.request("compute", {})
child = os.fork()
if child == 0:
    signal.alarm(10)
    try:
        if child_action == "request":
            client.request("compute", {})
        elif child_action == "close":
            client.close()
        else:
            atexit._run_exitfuncs()
    except RuntimeError as error:
        print("child:", error, flush=True)
    finally:
        os._exit(0)
print("child status:", os.waitpid(child, 0)[1], flush=True)
try:
    print("parent:", client.request("compute", {}), flush=True)
finally:
    client.proc.kill()
"""

_CLOSE_INPUT_THEN_ANSWER = """
import os
import sys
import time

sys.stdin.readline()
os.close(0)
print("input closed", file=sys.stderr, flush=True)
while not os.path.exists({answer_when_exists!r}):
    time.sleep(0.005)
print('{{"id": 1, "type": "fnnx_stdio_response", "body": "answered"}}', flush=True)
time.sleep(60)
"""

_MODEL = """
import importlib.util
import os
import sys

from fnnx.variants.pyfunc import PyFunc


class Model(PyFunc):
    def warmup(self):
        if self.fnnx_context.get_value("fail_warmup"):
            raise RuntimeError("cannot load weights")

    def compute(self, inputs, dynamic_attributes):
        if inputs["x"].get("exit"):
            print("killed while computing", file=sys.stderr, flush=True)
            os._exit(3)
        names = ("local_probe", "client", "worker")
        return {"y": {name: importlib.util.find_spec(name) is not None for name in names}}

    async def compute_async(self, inputs, dynamic_attributes):
        return self.compute(inputs, dynamic_attributes)
"""

_POOL_MODEL = f"""
{_LEAD_PROCESS_GROUP}
import multiprocessing
import signal
from concurrent.futures import ProcessPoolExecutor

from fnnx.variants.pyfunc import PyFunc


class Model(PyFunc):
    def warmup(self):
        context = multiprocessing.get_context("fork")
        self.pool = ProcessPoolExecutor(max_workers=2, mp_context=context)
        self.pool.submit(int).result()

    def compute(self, inputs, dynamic_attributes):
        os.kill(os.getpid(), signal.SIGKILL)

    async def compute_async(self, inputs, dynamic_attributes):
        return self.compute(inputs, dynamic_attributes)
"""

_ENVIRONMENT_WORKER = """
import json
import sys

for line in sys.stdin:
    response = {
        "id": json.loads(line)["id"],
        "body": {"y": {"worker": __file__, "argv": sys.argv[1:]}},
        "status": "ok",
        "type": "fnnx_stdio_response",
    }
    print(json.dumps(response), flush=True)
"""


class _CurrentPythonEnvManager(BaseEnvManager):
    def ensure(self) -> None:
        pass

    def python_cmd(self, argv: list[str]) -> list[str]:
        return [sys.executable, "-u", *argv]


class _RecordingClient:
    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    def request(
        self, handler: str, body: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        self.timeouts.append(timeout)
        return {}

    def close(self) -> None:
        pass


def _start(call: Callable[[], Any]) -> "queue.Queue[Any]":
    outcome: queue.Queue[Any] = queue.Queue()

    def run() -> None:
        try:
            outcome.put(call())
        except Exception as error:
            outcome.put(error)

    threading.Thread(target=run, daemon=True).start()
    return outcome


def _outcome(outcome: "queue.Queue[Any]") -> Any:
    try:
        return outcome.get(timeout=_HANG_GUARD_S)
    except queue.Empty:
        raise AssertionError("the request hangs") from None


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _HANG_GUARD_S
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition was never met")
        time.sleep(0.005)


def _kill_process_group(leader: int) -> None:
    try:
        os.killpg(leader, signal.SIGKILL)
    except ProcessLookupError:
        pass


class TestStdIOClientWorkerExit(unittest.TestCase):
    def _client(self, script: str) -> StdIOClient:
        client = StdIOClient([sys.executable, "-u", "-c", script])
        self.addCleanup(client.proc.wait)
        self.addCleanup(client.proc.kill)
        self.addCleanup(client.close)
        return client

    def _assert_exit_error(self, error: Any, code: int, stderr: str) -> None:
        self.assertIsInstance(error, RuntimeError)
        self.assertIn(f"exited with code {code}", str(error))
        self.assertIn(stderr, str(error))

    def test_request_raises_when_the_worker_exits_at_start(self) -> None:
        client = self._client("import sys; sys.exit('cannot start')")

        error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, 1, "cannot start")

    def test_waiting_request_raises_when_the_worker_exits(self) -> None:
        client = self._client(_EXIT_AFTER_REQUESTS.format(count=1))

        error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, 4, "root cause")
        self.assertEqual(client._inflight, {})

    def test_every_waiting_request_raises_when_the_worker_exits(self) -> None:
        client = self._client(_EXIT_AFTER_REQUESTS.format(count=4))

        outcomes = [_start(lambda: client.request("compute", {})) for _ in range(4)]

        for outcome in outcomes:
            self._assert_exit_error(_outcome(outcome), 4, "root cause")

    def test_request_after_the_exit_raises(self) -> None:
        client = self._client("import sys; sys.exit('cannot start')")
        client.proc.wait(timeout=_HANG_GUARD_S)

        error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, 1, "cannot start")

    def test_request_registered_after_the_read_loop_ended_raises(self) -> None:
        client = self._client("import sys; sys.exit('cannot start')")
        client.proc.wait(timeout=_HANG_GUARD_S)
        client._reader.join(timeout=_HANG_GUARD_S)

        with (
            patch.object(client, "_ensure_alive"),
            patch.object(client.proc, "stdin"),
        ):
            error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, 1, "cannot start")
        self.assertEqual(client._inflight, {})

    def test_broken_pipe_raises_the_exit_error(self) -> None:
        client = self._client("import sys; sys.exit('cannot start')")
        client.proc.wait(timeout=_HANG_GUARD_S)
        client._reader.join(timeout=_HANG_GUARD_S)
        client._watcher.join(timeout=_HANG_GUARD_S)
        client._stopped = False

        with patch.object(client, "_ensure_alive"):
            error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, 1, "cannot start")
        self.assertEqual(client._inflight, {})

    def test_broken_pipe_does_not_fail_another_waiting_request(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            answer = Path(temporary_directory) / "answer"
            client = self._client(
                _CLOSE_INPUT_THEN_ANSWER.format(answer_when_exists=str(answer))
            )
            first = _start(lambda: client.request("compute", {}))
            _wait_until(lambda: "input closed" in client._stderr_buf)

            with patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.05):
                error = _outcome(_start(lambda: client.request("compute", {})))
            answer.touch()

            self.assertIsInstance(error, RuntimeError)
            self.assertIn("without exiting", str(error))
            self.assertEqual(_outcome(first), "answered")

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_forked_child_that_keeps_the_pipes_open_does_not_hang(self) -> None:
        client = self._client(_FORK_AND_DIE)
        self.addCleanup(_kill_process_group, client.proc.pid)

        with patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.5):
            error = _outcome(_start(lambda: client.request("compute", {})))

        self._assert_exit_error(error, -signal.SIGKILL, "root cause")

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_reply_written_before_the_worker_died_is_delivered(self) -> None:
        client = self._client(_FORK_AND_DIE)
        self.addCleanup(_kill_process_group, client.proc.pid)

        result = _outcome(_start(lambda: client.request("answer", {})))

        self.assertEqual(result, "answered")

    def test_replies_are_delivered_when_the_reader_outlasts_the_grace_period(
        self,
    ) -> None:
        client = self._client(_ANSWER_TWO_REQUESTS_AND_EXIT)
        parse = json.loads

        def parse_slowly(line: str) -> Any:
            client.proc.wait()
            time.sleep(0.6)
            return parse(line)

        with (
            patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.4),
            patch("fnnx.handlers.stdio.client.json.loads", parse_slowly),
        ):
            first = _start(lambda: client.request("compute", {}))
            _wait_until(lambda: 1 in client._inflight)
            second = _start(lambda: client.request("compute", {}))
            results = [_outcome(first), _outcome(second)]

        self.assertEqual(results, [{"answer_to": 1}, {"answer_to": 2}])

    def test_request_raises_when_only_the_worker_output_closes(self) -> None:
        client = self._client(
            "import os, sys; sys.stdin.readline(); os.close(1); sys.stdin.read()"
        )

        with patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.05):
            error = _outcome(_start(lambda: client.request("compute", {})))

        self.assertIsInstance(error, RuntimeError)
        self.assertIn("without exiting", str(error))

    def test_child_that_keeps_stderr_open_does_not_block_the_error(self) -> None:
        # The child inherits stdin too, so it ends when the client closes the pipe.
        client = self._client(
            "import subprocess, sys\n"
            "child = 'import sys; sys.stdin.read()'\n"
            "subprocess.Popen([sys.executable, '-c', child], "
            "stdout=subprocess.DEVNULL)\n"
            "sys.exit('root cause')"
        )

        with patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.5):
            error = _outcome(_start(lambda: client.request("compute", {})))

        self.assertIsInstance(error, RuntimeError)
        self.assertIn("root cause", str(error))

    def test_close_releases_a_waiting_request(self) -> None:
        client = self._client(_NEVER_READ)
        outcome = _start(lambda: client.request("compute", {}))
        _wait_until(lambda: bool(client._inflight))

        with patch.object(client.proc, "terminate"):
            client.close()
            error = _outcome(outcome)

        self.assertIsInstance(error, RuntimeError)
        self.assertIn("Client is closed", str(error))

    def test_request_times_out(self) -> None:
        client = self._client(_NEVER_READ)

        error = _outcome(_start(lambda: client.request("compute", {}, timeout=0.05)))

        self.assertIsInstance(error, TimeoutError)
        self.assertEqual(client._inflight, {})

    def test_stuck_write_blocks_neither_timeouts_nor_close(self) -> None:
        client = self._client(_NEVER_READ)
        larger_than_the_pipe = {"x": "a" * 1_000_000}

        for body in (larger_than_the_pipe, {}):
            error = _outcome(
                _start(lambda: client.request("compute", body, timeout=0.05))
            )
            self.assertIsInstance(error, TimeoutError)

        waiting = _start(lambda: client.request("compute", {}))
        _wait_until(lambda: bool(client._inflight))
        with patch.object(client.proc, "terminate"):
            self.assertIsNone(_outcome(_start(client.close)))
        self.assertIn("Client is closed", str(_outcome(waiting)))

    def test_close_terminates_the_worker(self) -> None:
        client = self._client(_NEVER_READ)

        client.close()

        self.assertNotEqual(client.proc.wait(timeout=_HANG_GUARD_S), 0)

    def test_close_does_not_deadlock_in_a_thread_that_holds_the_lock(self) -> None:
        client = self._client(_NEVER_READ)

        def close_as_the_garbage_collector_would() -> None:
            with client._inflight_lock:
                client.close()

        closing = threading.Thread(
            target=close_as_the_garbage_collector_would, daemon=True
        )
        closing.start()
        closing.join(timeout=5)

        self.assertFalse(closing.is_alive())

    def test_close_ends_a_worker_that_ignores_termination(self) -> None:
        client = self._client("import sys; sys.stdin.read()")

        with patch.object(client.proc, "terminate"):
            client.close()
            client.proc.wait(timeout=_HANG_GUARD_S)

        self.assertEqual(client.proc.returncode, 0)

    def test_late_reply_does_not_reach_another_request(self) -> None:
        client = self._client(_ANSWER_TWO_REQUESTS_LATE)

        error = _outcome(_start(lambda: client.request("compute", {}, timeout=0.05)))
        result = _outcome(_start(lambda: client.request("compute", {})))

        self.assertIsInstance(error, TimeoutError)
        self.assertEqual(result, {"answer_to": 2})


@unittest.skipUnless(hasattr(os, "fork"), "requires fork")
class TestStdIOClientAfterFork(unittest.TestCase):
    def _run_host(self, child_action: str) -> list[str]:
        command = [sys.executable, "-W", "ignore", "-c", _FORKING_HOST]
        host = subprocess.run(
            [*command, child_action, _ANSWER_EVERY_REQUEST],
            capture_output=True,
            text=True,
            timeout=_HANG_GUARD_S,
        )
        return host.stdout.splitlines()

    def test_request_in_a_forked_child_raises(self) -> None:
        self.assertEqual(
            self._run_host("request"),
            [
                "child: Client cannot be used after a fork",
                "child status: 0",
                "parent: ok",
            ],
        )

    def test_worker_survives_a_forked_child_that_closes_or_exits(self) -> None:
        for child_action in ("close", "exit"):
            with self.subTest(child_action=child_action):
                self.assertEqual(
                    self._run_host(child_action), ["child status: 0", "parent: ok"]
                )


class TestStdIOHandlerRequestTimeout(unittest.TestCase):
    def _recorded_timeouts(self, config: StdIOHandlerConfig) -> list[float | None]:
        handler = object.__new__(StdIOHandler)
        handler.handler_config = config
        handler.input_specs = {}
        handler.output_specs = {}
        client = _RecordingClient()
        handler._client = cast(Any, client)
        with ThreadPoolExecutor(max_workers=1) as executor:
            handler._executor = executor
            handler.compute({}, {})
            asyncio.run(handler.compute_async({}, {}))
        return client.timeouts

    def test_configured_timeout_reaches_both_compute_methods(self) -> None:
        config = StdIOHandlerConfig(request_timeout_s=1.5)
        self.assertEqual(self._recorded_timeouts(config), [1.5, 1.5])

    def test_requests_have_no_timeout_by_default(self) -> None:
        self.assertEqual(self._recorded_timeouts(StdIOHandlerConfig()), [None, None])


class TestStdIOHandlerWorker(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)

    def _handler(
        self, extra_values: dict[str, Any] | None = None, model: str = _MODEL
    ) -> StdIOHandler:
        source = self.root / "model.py"
        source.write_text(model, encoding="utf-8")
        builder = PyfuncBuilder(PyFuncSpec(str(source), "Model"))
        builder.define_dtype("ext::record", {"type": "object"})
        builder.add_input(JSON(name="x", content_type="JSON", dtype="ext::record"))
        builder.add_output(JSON(name="y", content_type="JSON", dtype="ext::record"))
        builder.set_extra_values(extra_values or {})
        artifact = self.root / "model.fnnx"
        builder.save(str(artifact))

        handler = StdIOHandler(
            str(artifact),
            DeviceMap(accelerator="cpu", node_device_map={}),
            StdIOHandlerConfig(env_manager=_CurrentPythonEnvManager),
        )
        self.addCleanup(handler._client.proc.wait)
        self.addCleanup(handler._client.proc.kill)
        self.addCleanup(handler._client.close)
        return handler

    def test_compute_raises_when_the_model_fails_to_load(self) -> None:
        handler = self._handler({"fail_warmup": True})

        error = _outcome(_start(lambda: handler.compute({"x": {}}, {})))

        self.assertIsInstance(error, RuntimeError)
        self.assertIn("exited with code 1", str(error))
        self.assertIn("cannot load weights", str(error))

    def test_compute_raises_when_the_worker_dies_while_computing(self) -> None:
        handler = self._handler()

        error = _outcome(_start(lambda: handler.compute({"x": {"exit": True}}, {})))

        self.assertIsInstance(error, RuntimeError)
        self.assertIn("exited with code 3", str(error))
        self.assertIn("killed while computing", str(error))

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_compute_raises_when_the_dead_worker_leaves_a_process_pool(self) -> None:
        handler = self._handler(model=_POOL_MODEL)
        self.addCleanup(_kill_process_group, handler._client.proc.pid)

        with patch("fnnx.handlers.stdio.client._EXIT_GRACE_S", 0.2):
            error = _outcome(_start(lambda: handler.compute({"x": {}}, {})))

        self.assertIsInstance(error, RuntimeError)
        self.assertIn(f"exited with code {-signal.SIGKILL}", str(error))

    def test_worker_cannot_import_local_or_handler_modules(self) -> None:
        (self.root / "local_probe.py").write_text("", encoding="utf-8")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        handler = self._handler()

        result = _outcome(_start(lambda: handler.compute({"x": {}}, {})))

        self.assertEqual(
            result, {"y": {"local_probe": False, "client": False, "worker": False}}
        )

    def test_worker_comes_from_the_fnnx_of_the_environment(self) -> None:
        package = self.root / "environment" / "fnnx"
        worker = package / "handlers" / "stdio" / "worker.py"
        worker.parent.mkdir(parents=True)
        for directory in (package, package / "handlers", worker.parent):
            (directory / "__init__.py").touch()
        worker.write_text(_ENVIRONMENT_WORKER, encoding="utf-8")

        with patch.dict(os.environ, {"PYTHONPATH": str(package.parent)}):
            handler = self._handler()
        result = _outcome(_start(lambda: handler.compute({"x": {}}, {})))

        self.assertIsInstance(result, dict)
        self.assertEqual(result["y"]["worker"], str(worker))
        self.assertEqual(result["y"]["argv"][:2], ["--model", handler.model_path])


if __name__ == "__main__":
    unittest.main()
