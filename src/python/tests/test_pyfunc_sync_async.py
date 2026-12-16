import asyncio
import contextvars
import gc
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
import unittest
import warnings
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from unittest import mock

from fnnx.extras.builder import PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON
from fnnx.handlers.local import LocalHandler
from fnnx.runtime import Runtime
from fnnx.variants.pyfunc import AsyncPyFunc, PyFunc, SyncPyFunc

# Every wait that a broken implementation could leave hanging is bounded, so a
# regression fails the test instead of stalling the suite.
_WAIT = 30

_SYNC_MODEL = """
import threading

from fnnx.variants.pyfunc import SyncPyFunc


class Model(SyncPyFunc):
    def __init__(self, context):
        super().__init__(context)
        self.caller_loop_ran = threading.Event()

    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        x = inputs["x"]
        if x["op"] == "wait_for_caller_loop":
            return {"y": self.caller_loop_ran.wait(30)}
        return {"y": x["value"] * 2}
"""

_SYNC_MODEL_OVERRIDING_COMPUTE_ASYNC = """
from fnnx.variants.pyfunc import SyncPyFunc


class Model(SyncPyFunc):
    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        return {"y": "compute"}

    async def compute_async(self, inputs, dynamic_attributes):
        return {"y": "override"}
"""

_ASYNC_MODEL = """
import asyncio
import contextvars
import threading

from fnnx.variants.pyfunc import AsyncPyFunc


async def sleep_until_cancelled(cancelled):
    try:
        await asyncio.sleep(3600)
    except asyncio.CancelledError:
        cancelled.set()
        raise


class Model(AsyncPyFunc):
    def __init__(self, context):
        super().__init__(context)
        self.request_id = contextvars.ContextVar("request_id")
        self.seen = []
        self.queue = asyncio.Queue()
        self.takers_waiting = threading.Semaphore(0)
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.arrived = 0
        self.everyone_arrived = asyncio.Event()

    def warmup(self):
        pass

    async def compute_async(self, inputs, dynamic_attributes):
        self.seen.append((asyncio.get_running_loop(), threading.current_thread()))
        x = inputs["x"]
        op = x["op"]
        if op == "echo":
            return {"y": x["value"]}
        if op == "take":
            self.takers_waiting.release()
            return {"y": await asyncio.wait_for(self.queue.get(), 30)}
        if op == "put":
            await self.queue.put(x["value"])
            return {"y": "put"}
        if op == "meet":
            self.arrived += 1
            if self.arrived == x["expected"]:
                self.everyone_arrived.set()
            await asyncio.wait_for(self.everyone_arrived.wait(), 30)
            return {"y": "met"}
        if op == "fail":
            raise ValueError("model failed")
        if op == "block":
            self.started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), 30)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        if op == "context":
            return {"y": self.request_id.get("unset")}
        if op == "spawn":
            self.pending = asyncio.ensure_future(sleep_until_cancelled(self.cancelled))
            return {"y": "spawned"}
        if op == "nested":
            return self.compute({"x": {"op": "echo", "value": 1}}, dynamic_attributes)
        raise AssertionError(op)
"""

_ASYNC_MODEL_OVERRIDING_COMPUTE = """
from fnnx.variants.pyfunc import AsyncPyFunc


class Model(AsyncPyFunc):
    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        return {"y": "override"}

    async def compute_async(self, inputs, dynamic_attributes):
        return {"y": "compute_async"}
"""

_ASYNC_MODEL_WITHOUT_SUPER_INIT = """
import asyncio

from fnnx.variants.pyfunc import AsyncPyFunc


class Model(AsyncPyFunc):
    def __init__(self, context):
        self.lock = asyncio.Lock()

    def warmup(self):
        pass

    async def compute_async(self, inputs, dynamic_attributes):
        async with self.lock:
            return {"y": inputs["x"]["value"]}
"""

_PLAIN_MODEL = """
import asyncio
import threading

from fnnx.variants.pyfunc import PyFunc


class Model(PyFunc):
    def warmup(self):
        self.seen = []

    def compute(self, inputs, dynamic_attributes):
        return {"y": "compute"}

    async def compute_async(self, inputs, dynamic_attributes):
        self.seen.append((asyncio.get_running_loop(), threading.current_thread()))
        return {"y": "compute_async"}
"""

_EXIT_SCRIPT = """
import asyncio
import sys

from fnnx.runtime import Runtime

kept = Runtime(sys.argv[1])
# onnxruntime may print hardware warnings while it is imported.
print("loaded", file=sys.stderr, flush=True)
kept.compute({"x": {"op": "echo", "value": 1}}, {})
asyncio.run(kept.compute_async({"x": {"op": "echo", "value": 2}}, {}))

released = Runtime(sys.argv[1])
released.compute({"x": {"op": "echo", "value": 1}}, {})
del released

print("done")
"""


def _echo(value: Any) -> dict[str, Any]:
    return {"x": {"op": "echo", "value": value}}


def _op(op: str, **fields: Any) -> dict[str, Any]:
    return {"x": {"op": op, **fields}}


def _start_thread(target: Callable[[], Any]) -> tuple[threading.Thread, Future[Any]]:
    outcome: Future[Any] = Future()

    def run() -> None:
        try:
            outcome.set_result(target())
        except BaseException as error:
            outcome.set_exception(error)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


class _PyFuncModelTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _build(self, source: str) -> str:
        source_path = self.root / "model.py"
        source_path.write_text(source, encoding="utf-8")
        builder = PyfuncBuilder(PyFuncSpec(str(source_path), "Model"))
        builder.define_dtype("ext::record", {"type": "object"})
        builder.add_input(JSON(name="x", content_type="JSON", dtype="ext::record"))
        builder.add_output(JSON(name="y", content_type="JSON", dtype="ext::record"))
        artifact = self.root / "model.fnnx"
        builder.save(str(artifact))
        return str(artifact)

    def _runtime(self, source: str) -> Runtime:
        runtime = Runtime(self._build(source))
        handler = runtime.handler
        assert isinstance(handler, LocalHandler)
        self.addCleanup(handler.executor.shutdown)
        self.addCleanup(handler.op_executor.shutdown)
        return runtime

    def _model(self, runtime: Runtime) -> Any:
        handler = runtime.handler
        assert isinstance(handler, LocalHandler)
        return getattr(handler.vrt, "pyfunc")


class TestSyncPyFunc(_PyFuncModelTestCase):
    def test_both_entry_points_give_the_same_result(self) -> None:
        runtime = self._runtime(_SYNC_MODEL)

        self.assertEqual(runtime.compute(_echo(21), {}), {"y": 42})
        self.assertEqual(asyncio.run(runtime.compute_async(_echo(21), {})), {"y": 42})

    def test_compute_async_keeps_the_caller_loop_running(self) -> None:
        runtime = self._runtime(_SYNC_MODEL)
        model = self._model(runtime)

        async def scenario() -> dict[str, Any]:
            asyncio.get_running_loop().call_soon(model.caller_loop_ran.set)
            return await runtime.compute_async(_op("wait_for_caller_loop"), {})

        self.assertEqual(asyncio.run(scenario()), {"y": True})

    def test_overridden_compute_async_is_used(self) -> None:
        runtime = self._runtime(_SYNC_MODEL_OVERRIDING_COMPUTE_ASYNC)

        self.assertEqual(runtime.compute({"x": {}}, {}), {"y": "compute"})
        self.assertEqual(
            asyncio.run(runtime.compute_async({"x": {}}, {})), {"y": "override"}
        )


class TestAsyncPyFunc(_PyFuncModelTestCase):
    def test_both_entry_points_run_on_one_background_loop(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)

        async def compute_async() -> tuple[dict[str, Any], asyncio.AbstractEventLoop]:
            result = await runtime.compute_async(_echo("async"), {})
            return result, asyncio.get_running_loop()

        self.assertEqual(runtime.compute(_echo("sync"), {}), {"y": "sync"})
        result, caller_loop = asyncio.run(compute_async())
        self.assertEqual(result, {"y": "async"})

        (sync_loop, sync_thread), (async_loop, async_thread) = model.seen
        self.assertIs(sync_loop, async_loop)
        self.assertIs(sync_thread, async_thread)
        self.assertIsNot(async_loop, caller_loop)
        self.assertIsNot(sync_thread, threading.current_thread())
        self.assertTrue(sync_thread.daemon)

    def test_mixed_entry_points_share_loop_bound_primitives(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)

        async def scenario() -> list[Any]:
            # Two takers wait on one queue from different entry points; a queue
            # bound to one loop refuses a waiter from another.
            async_taker = asyncio.ensure_future(runtime.compute_async(_op("take"), {}))
            self.assertTrue(
                await asyncio.to_thread(model.takers_waiting.acquire, True, _WAIT)
            )
            _, sync_taker = _start_thread(lambda: runtime.compute(_op("take"), {}))
            self.assertTrue(
                await asyncio.to_thread(model.takers_waiting.acquire, True, _WAIT)
            )
            await asyncio.to_thread(runtime.compute, _op("put", value=1), {})
            await runtime.compute_async(_op("put", value=2), {})
            return [await async_taker, await asyncio.wrap_future(sync_taker)]

        self.assertEqual(asyncio.run(scenario()), [{"y": 1}, {"y": 2}])

    def test_compute_works_inside_a_running_loop(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)

        async def scenario() -> dict[str, Any]:
            return runtime.compute(_echo(5), {})

        self.assertEqual(asyncio.run(scenario()), {"y": 5})

    def test_calls_overlap(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        meet = _op("meet", expected=4)

        async def scenario() -> list[Any]:
            threads = [
                _start_thread(lambda: runtime.compute(meet, {})) for _ in range(2)
            ]
            in_loop = await asyncio.gather(
                runtime.compute_async(meet, {}), runtime.compute_async(meet, {})
            )
            in_threads = [await asyncio.wrap_future(outcome) for _, outcome in threads]
            return [*in_loop, *in_threads]

        self.assertEqual(asyncio.run(scenario()), [{"y": "met"}] * 4)

    def test_concurrent_first_calls_start_one_loop(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)
        callers = 8
        barrier = threading.Barrier(callers)

        def call() -> dict[str, Any]:
            barrier.wait(_WAIT)
            return runtime.compute(_echo(1), {})

        threads = [_start_thread(call) for _ in range(callers)]
        results = [outcome.result(_WAIT) for _, outcome in threads]

        self.assertEqual(results, [{"y": 1}] * callers)
        self.assertEqual(len({id(loop) for loop, _ in model.seen}), 1)

    def test_exceptions_reach_both_callers(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)

        with self.assertRaisesRegex(ValueError, "model failed"):
            runtime.compute(_op("fail"), {})
        with self.assertRaisesRegex(ValueError, "model failed"):
            asyncio.run(runtime.compute_async(_op("fail"), {}))

    def test_cancelling_the_awaiting_caller_cancels_the_model(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)

        async def scenario() -> None:
            call = asyncio.ensure_future(runtime.compute_async(_op("block"), {}))
            self.assertTrue(await asyncio.to_thread(model.started.wait, _WAIT))
            call.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await call

        asyncio.run(scenario())
        self.assertTrue(model.cancelled.wait(_WAIT))

    def test_interrupted_sync_wait_cancels_the_model(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)

        def interrupted_wait(future: Future[Any], timeout: float | None = None) -> Any:
            model.started.wait(_WAIT)
            raise KeyboardInterrupt

        with mock.patch.object(Future, "result", interrupted_wait):
            with self.assertRaises(KeyboardInterrupt):
                runtime.compute(_op("block"), {})

        self.assertTrue(model.cancelled.wait(_WAIT))
        self.assertEqual(runtime.compute(_echo(1), {}), {"y": 1})

    def test_contextvars_reach_the_model(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        request_id: contextvars.ContextVar[str] = self._model(runtime).request_id

        def run_in_context() -> list[Any]:
            request_id.set("sync-and-async")
            return [
                runtime.compute(_op("context"), {}),
                asyncio.run(runtime.compute_async(_op("context"), {})),
            ]

        self.assertEqual(
            contextvars.copy_context().run(run_in_context),
            [{"y": "sync-and-async"}] * 2,
        )

    def test_compute_from_the_model_loop_raises(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)

        async def compute_async() -> dict[str, Any]:
            return await asyncio.wait_for(
                runtime.compute_async(_op("nested"), {}), _WAIT
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            with self.assertRaisesRegex(RuntimeError, "own event loop.*compute_async"):
                asyncio.run(compute_async())
            with self.assertRaisesRegex(RuntimeError, "own event loop.*compute_async"):
                runtime.compute(_op("nested"), {})
            gc.collect()

        unawaited = [w for w in caught if "never awaited" in str(w.message)]
        self.assertEqual(unawaited, [])

    def test_overridden_compute_is_used(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL_OVERRIDING_COMPUTE)

        self.assertEqual(runtime.compute({"x": {}}, {}), {"y": "override"})
        self.assertEqual(
            asyncio.run(runtime.compute_async({"x": {}}, {})), {"y": "compute_async"}
        )

    def test_model_that_skips_super_init_works(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL_WITHOUT_SUPER_INIT)

        self.assertEqual(runtime.compute(_echo(3), {}), {"y": 3})
        self.assertEqual(asyncio.run(runtime.compute_async(_echo(4), {})), {"y": 4})


class TestAsyncPyFuncLifetime(_PyFuncModelTestCase):
    def _loop_of(self, runtime: Runtime) -> tuple[Any, Any]:
        runtime.compute(_echo(1), {})
        return self._model(runtime).seen[0]

    def test_releasing_the_model_stops_the_thread_and_closes_the_loop(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        loop, thread = self._loop_of(runtime)
        model = weakref.ref(self._model(runtime))

        del runtime
        gc.collect()

        self.assertIsNone(model())
        thread.join(_WAIT)
        self.assertFalse(thread.is_alive())
        self.assertTrue(loop.is_closed())

    def test_releasing_the_model_cancels_its_leftover_tasks(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        runtime.compute(_op("spawn"), {})
        loop, thread = self._model(runtime).seen[0]
        cancelled = self._model(runtime).cancelled

        del runtime
        gc.collect()

        thread.join(_WAIT)
        self.assertTrue(cancelled.is_set())
        self.assertTrue(loop.is_closed())

    def test_model_released_on_its_own_loop_thread(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        loop, thread = self._loop_of(runtime)
        box = [self._model(runtime)]
        model = weakref.ref(box[0])
        del runtime

        async def release() -> None:
            box.clear()
            gc.collect()

        asyncio.run_coroutine_threadsafe(release(), loop).result(_WAIT)

        self.assertIsNone(model())
        thread.join(_WAIT)
        self.assertFalse(thread.is_alive())
        self.assertTrue(loop.is_closed())

    def _run_in_fork(self, call: Callable[[], Any]) -> Any:
        read_fd, write_fd = os.pipe()
        with warnings.catch_warnings():
            # Python 3.12+ warns about forking a process that runs threads.
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            status = 1
            try:
                os.close(read_fd)
                signal.alarm(_WAIT)
                os.write(write_fd, json.dumps(call()).encode())
                status = 0
            except BaseException:
                os.write(write_fd, traceback.format_exc().encode())
            finally:
                os._exit(status)
        os.close(write_fd)
        with os.fdopen(read_fd) as reader:
            output = reader.read()
        _, wait_status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(wait_status), 0, output)
        return json.loads(output)

    def _both_entry_points(self, runtime: Runtime) -> list[Any]:
        return [
            runtime.compute(_echo("sync"), {}),
            asyncio.run(runtime.compute_async(_echo("async"), {})),
        ]

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_fork_before_the_first_call(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        expected = [{"y": "sync"}, {"y": "async"}]

        self.assertEqual(
            self._run_in_fork(lambda: self._both_entry_points(runtime)), expected
        )
        self.assertEqual(self._both_entry_points(runtime), expected)

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_fork_after_the_first_call(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        expected = [{"y": "sync"}, {"y": "async"}]
        self.assertEqual(self._both_entry_points(runtime), expected)

        self.assertEqual(
            self._run_in_fork(lambda: self._both_entry_points(runtime)), expected
        )
        self.assertEqual(self._both_entry_points(runtime), expected)

    def test_interpreter_exit_is_clean(self) -> None:
        artifact = self._build(_ASYNC_MODEL)
        completed = subprocess.run(
            [sys.executable, "-W", "default", "-c", _EXIT_SCRIPT, artifact],
            capture_output=True,
            text=True,
            timeout=120,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "done\n")
        self.assertEqual(completed.stderr.partition("loaded\n")[1:], ("loaded\n", ""))


class TestAsyncPyFuncInBrowser(_PyFuncModelTestCase):
    def test_compute_async_runs_on_the_page_loop_and_compute_raises(self) -> None:
        runtime = self._runtime(_ASYNC_MODEL)
        model = self._model(runtime)

        async def compute_async() -> tuple[dict[str, Any], asyncio.AbstractEventLoop]:
            result = await runtime.compute_async(_echo("browser"), {})
            return result, asyncio.get_running_loop()

        with mock.patch.object(sys, "platform", "emscripten"):
            with self.assertRaisesRegex(RuntimeError, "use compute_async"):
                runtime.compute(_echo("browser"), {})
            result, page_loop = asyncio.run(compute_async())

        self.assertEqual(result, {"y": "browser"})
        self.assertEqual(model.seen, [(page_loop, threading.current_thread())])


class TestPyFuncBaseClasses(_PyFuncModelTestCase):
    def test_required_methods(self) -> None:
        self.assertEqual(
            PyFunc.__abstractmethods__, {"warmup", "compute", "compute_async"}
        )
        self.assertEqual(SyncPyFunc.__abstractmethods__, {"warmup", "compute"})
        self.assertEqual(AsyncPyFunc.__abstractmethods__, {"warmup", "compute_async"})

    def test_plain_pyfunc_calls_both_methods_directly(self) -> None:
        runtime = self._runtime(_PLAIN_MODEL)
        model = self._model(runtime)

        async def compute_async() -> tuple[dict[str, Any], asyncio.AbstractEventLoop]:
            result = await runtime.compute_async({"x": {}}, {})
            return result, asyncio.get_running_loop()

        self.assertEqual(runtime.compute({"x": {}}, {}), {"y": "compute"})
        result, caller_loop = asyncio.run(compute_async())
        self.assertEqual(result, {"y": "compute_async"})
        self.assertEqual(model.seen, [(caller_loop, threading.current_thread())])


if __name__ == "__main__":
    unittest.main()
