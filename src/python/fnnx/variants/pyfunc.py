from fnnx.device import DeviceConfig, DeviceMap
from fnnx.utils import to_thread
from fnnx.variants._base import BaseVariant, OpInstance
from fnnx.variants._common.validators import validating_op_instance
from abc import ABC, abstractmethod
import asyncio
from collections.abc import Callable, Coroutine
from contextlib import contextmanager
import os
import sys
from os.path import join as pjoin, relpath
from os import walk
import threading
from threading import Lock
import importlib.util
import uuid
import warnings
import weakref
from typing import Any

_pyfunc_lock = Lock()


@contextmanager
def temp_sys_path(extra_modules_path: str, lock):
    with lock:
        sys.path.insert(0, extra_modules_path)
        original_modules = set(sys.modules.keys())
        try:
            yield
        finally:
            for name in set(sys.modules.keys()) - original_modules:
                mod = sys.modules.get(name)
                if mod and (getattr(mod, "__file__", "") or "").startswith(
                    extra_modules_path
                ):
                    sys.modules.pop(name, None)
            sys.path.pop(0)


class Context:
    def __init__(
        self,
        model_path: str,
        ops: dict[str, OpInstance],
        executor,
        accelerator: str | DeviceMap,
        values: dict | None = None,
        device_config: dict | str | None = None,
    ):
        self._values = values or {}
        self._ops = ops
        self.executor = executor
        self._accelerator = accelerator
        accelerator_name = (
            accelerator.accelerator
            if isinstance(accelerator, DeviceMap)
            else accelerator
        )
        self.device_config = DeviceConfig(
            accelerator=accelerator_name, device_config=device_config
        )

        # make an index of files and their absolute paths
        self.files: dict[str, str] = {}
        self.dir: dict[str, str] = {}
        self._scan(model_path)

    @property
    def accelerator(self) -> str | DeviceMap:
        return self._deprecated_accelerator("accelerator")

    @property
    def device(self) -> str | DeviceMap:
        return self._deprecated_accelerator("device")

    def _deprecated_accelerator(self, name: str) -> str | DeviceMap:
        warnings.warn(
            f"Context.{name} is deprecated and will be removed in a future release; "
            "use Context.device_config.accelerator instead",
            DeprecationWarning,
            stacklevel=3,
        )
        return self._accelerator

    def _scan(self, model_path):
        scan_path = pjoin(model_path, "variant_artifacts", "extra_files")
        for root, dirs, files in walk(scan_path):
            for file in files:
                full_path = pjoin(root, file)
                relative_path = relpath(full_path, scan_path)
                self.files[relative_path] = full_path
            for dir in dirs:
                full_path = pjoin(root, dir)
                relative_path = relpath(full_path, scan_path)
                self.dir[relative_path] = full_path

    def get_filepath(self, file: str):
        return self.files.get(file, None)

    def get_dirpath(self, dir: str):
        return self.dir.get(dir, None)

    def get_op_instance(self, node_id: str):
        return self._ops.get(node_id, None)

    def get_value(self, key: str):
        return self._values.get(key, None)


class PyFunc(ABC):
    def __init__(self, context: Context):
        self.fnnx_context = context

    @abstractmethod
    def warmup(self):
        pass

    @abstractmethod
    def compute(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        pass

    @abstractmethod
    async def compute_async(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        pass


class SyncPyFunc(PyFunc):
    """A pyfunc that implements `compute`; the default `compute_async` runs it on
    `context.executor`.

    `compute` must not submit work to `context.executor` and wait for it: the default
    `compute_async` already occupies a worker of that executor (one by default), so
    it would hang.
    """

    async def compute_async(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        return await to_thread(
            self.fnnx_context.executor, self.compute, inputs, dynamic_attributes
        )


_ComputeAsync = Callable[
    [dict[str, Any], dict[str, str]], Coroutine[Any, Any, dict[str, Any]]
]


def _run_loop(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    try:
        loop.run_forever()
    finally:
        try:
            tasks = asyncio.all_tasks(loop)
            for task in tasks:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()


def _stop_loop(loop: asyncio.AbstractEventLoop, owner_pid: int) -> None:
    # A forked child inherits this finalizer, but the loop belongs to the parent.
    if os.getpid() != owner_pid:
        return
    try:
        loop.call_soon_threadsafe(loop.stop)
    except RuntimeError:  # the loop thread already died and closed it
        pass


class _BackgroundLoop:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._finalizer: (
            weakref.finalize[[asyncio.AbstractEventLoop, int], _BackgroundLoop] | None
        ) = None

    def _running_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            loop, thread = self._loop, self._thread
            # The thread is also dead in a process forked after the first call.
            if loop is None or thread is None or not thread.is_alive():
                if self._finalizer is not None:
                    self._finalizer.detach()
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=_run_loop, args=(loop,), name="fnnx-pyfunc-loop", daemon=True
                )
                self._loop, self._thread = loop, thread
                self._finalizer = weakref.finalize(self, _stop_loop, loop, os.getpid())
                # At exit the daemon thread is simply abandoned; stopping it then would
                # race interpreter shutdown. (typeshed stubs this property as a slot.)
                self._finalizer.atexit = False  # type: ignore[misc]
                thread.start()
            return loop

    def run(
        self,
        compute_async: _ComputeAsync,
        inputs: dict[str, Any],
        dynamic_attributes: dict[str, str],
    ) -> dict[str, Any]:
        if threading.current_thread() is self._thread:
            raise RuntimeError(
                "AsyncPyFunc.compute was called from the model's own event loop, "
                "where it would deadlock; await compute_async instead"
            )
        loop = self._running_loop()
        future = asyncio.run_coroutine_threadsafe(
            compute_async(inputs, dynamic_attributes), loop
        )
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    async def run_async(
        self,
        compute_async: _ComputeAsync,
        inputs: dict[str, Any],
        dynamic_attributes: dict[str, str],
    ) -> dict[str, Any]:
        loop = self._running_loop()
        future = asyncio.run_coroutine_threadsafe(
            compute_async(inputs, dynamic_attributes), loop
        )
        return await asyncio.wrap_future(future)


class AsyncPyFunc(PyFunc):
    """A pyfunc that implements `compute_async`.

    Both `compute` and the runtime's `compute_async` run it on one background event
    loop owned by the instance, so clients, locks and queues it creates always stay on
    the same loop. In the browser (Pyodide) no thread can be started: there
    `compute_async` runs on the page's loop and the default `compute` raises.
    """

    def compute(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        if sys.platform == "emscripten":
            raise RuntimeError(
                "AsyncPyFunc.compute needs a background thread, which the browser "
                "cannot start; use compute_async instead"
            )
        return self._fnnx_background_loop().run(
            self.compute_async, inputs, dynamic_attributes
        )

    def _fnnx_background_loop(self) -> _BackgroundLoop:
        # Created lazily so that a subclass that skips super().__init__ still works;
        # setdefault makes concurrent first calls agree on one instance.
        background_loop = self.__dict__.get("_fnnx_loop")
        if background_loop is None:
            background_loop = self.__dict__.setdefault("_fnnx_loop", _BackgroundLoop())
        return background_loop


class PyFuncVariant(BaseVariant):
    def _post_init(self):
        self.context = Context(
            self.model_path,
            {
                op_id: validating_op_instance(instance)
                for op_id, instance in self.op_instances.items()
            },
            self.executor,
            self.device_map,
            values=self.variant_config.get("extra_values", None),
            device_config=self.device_map.variant_device_config,
        )
        self.pyfunc_file_path = pjoin(
            self.model_path, "variant_artifacts", "__pyfunc__.py"
        )
        self.pyfunc_classname = self.variant_config["pyfunc_classname"]
        cls = self.get_pyfunc()
        self.pyfunc = cls(self.context)

    def warmup(self):
        super().warmup()
        with temp_sys_path(
            pjoin(self.model_path, "variant_artifacts", "extra_modules"), _pyfunc_lock
        ):
            self.pyfunc.warmup()
        return self

    def get_pyfunc(self) -> type[PyFunc]:
        unique_module_name = f"temp_module_{uuid.uuid4().hex}"
        with temp_sys_path(
            pjoin(self.model_path, "variant_artifacts", "extra_modules"), _pyfunc_lock
        ):
            spec = importlib.util.spec_from_file_location(
                unique_module_name, self.pyfunc_file_path
            )
            if spec is None or spec.loader is None:
                raise ValueError(f"Could not load {self.pyfunc_file_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls = getattr(module, self.pyfunc_classname)

        if not issubclass(cls, PyFunc):
            raise ValueError(f"Class {cls} is not a subclass of PyFunc")
        return cls

    def compute(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        return self.pyfunc.compute(inputs, dynamic_attributes)

    async def compute_async(
        self, inputs: dict[str, Any], dynamic_attributes: dict[str, str]
    ) -> dict[str, Any]:
        if isinstance(self.pyfunc, AsyncPyFunc) and sys.platform != "emscripten":
            return await self.pyfunc._fnnx_background_loop().run_async(
                self.pyfunc.compute_async, inputs, dynamic_attributes
            )
        return await self.pyfunc.compute_async(inputs, dynamic_attributes)
