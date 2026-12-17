"""Exercise the workspace contract through separately compiled C translation units."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, helper
from test_extra_compiler_state_copies import _recurrence

from fnnx.extras.compilers.c import compile_bundle, compile_onnx

_COMPILERS = [cc for cc in ("gcc", "clang") if shutil.which(cc)]
_FLAGS = [
    "-std=c99",
    "-pedantic-errors",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Werror=vla",
    "-O2",
]


def _pipeline(directory: Path) -> None:
    from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle
    from test_extra_compiler_call_scratch import _transform

    shape = [1, 5, 2]
    spec = _spec(shape)
    stage = _transform([1, 5, 2])
    nodes = [
        _Node(f"stage{i}", stage, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(2)
    ]
    bundle = _write_bundle(
        directory / "pair.fnnx",
        nodes,
        [_manifest_tensor("v0", shape)],
        [_manifest_tensor("v2", shape)],
    )
    compile_bundle(bundle, directory, prefix="pair")


def _build(
    compiler: str, directory: Path, prefixes: tuple[str, ...], driver: str, *flags: str
) -> None:
    units = []
    for prefix in prefixes:
        source = directory / f"{prefix}.c"
        source.write_text(
            f'#define {prefix.upper()}_IMPLEMENTATION\n#include "{prefix}.h"\n',
            encoding="ascii",
        )
        unit = source.with_suffix(".o")
        subprocess.run(
            [compiler, *_FLAGS, "-c", str(source), "-o", str(unit)], check=True
        )
        units.append(unit)
        if sys.platform.startswith("linux") and shutil.which("objdump"):
            table = subprocess.check_output(["objdump", "-t", str(unit)], text=True)
            # Const pointer tables need relocations but never contain scratch.
            for line in table.splitlines():
                assert not set(line.split()) & {
                    ".data",
                    ".bss",
                    ".tbss",
                    ".tdata",
                    "*COM*",
                }, line
        if shutil.which("nm"):
            symbols = subprocess.check_output(["nm", "-u", str(unit)], text=True)
            external = {
                s.split()[-1].lstrip("_") for s in symbols.splitlines() if s.strip()
            }
            assert external.isdisjoint(
                {"malloc", "calloc", "realloc", "aligned_alloc", "alloca", "free"}
            )
    source = directory / "main.c"
    source.write_text(driver, encoding="ascii")
    exe = directory / "run"
    subprocess.run(
        [
            compiler,
            *_FLAGS,
            *flags,
            str(source),
            *map(str, units),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True, timeout=30)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_static_and_automatic_workspaces_can_share_model_headers(
    tmp_path: Path, compiler: str
) -> None:
    _pipeline(tmp_path)
    v = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "plain",
        [v("x", T.FLOAT, [10])],
        [v("y", T.FLOAT, [10])],
    )
    compile_onnx(
        helper.make_model_gen_version(
            graph, opset_imports=[helper.make_opsetid("", 18)]
        ),
        tmp_path,
    )
    _build(
        compiler,
        tmp_path,
        ("pair", "plain"),
        """
#include <assert.h>
#include <math.h>
#include <string.h>
#include "pair.h"
#include "plain.h"

static union { pair_workspace_t pair; plain_workspace_t plain; } shared;
struct probe { char pad; pair_workspace_t workspace; };

int main(void) {
    pair_workspace_t local;
    float x[10] = {0}, y[10] = {-15}, z[10];
    assert(PAIR_WORKSPACE_BYTES == sizeof local);
    assert(PAIR_WORKSPACE_ALIGNMENT == offsetof(struct probe, workspace));
    assert(PAIR_TOTAL_BYTES == PAIR_WEIGHTS_BYTES + sizeof local);
    assert(PAIR_ARENA_BYTES > 0 && PAIR_ARENA_BYTES <= sizeof local);
    assert(PLAIN_ARENA_BYTES == 0 && PLAIN_WORKSPACE_BYTES == 1);
    assert(pair_run(x, y, NULL) == PAIR_ERROR_INVALID_ARGUMENT);
    assert(pair_node_stage0_run(x, y, NULL) == PAIR_ERROR_INVALID_ARGUMENT);
    assert(pair_node_stage1_run(x, y, NULL) == PAIR_ERROR_INVALID_ARGUMENT);
    assert(plain_run(x, y, NULL) == PLAIN_ERROR_INVALID_ARGUMENT);
    assert(y[0] == -15);
    for (int step = 1; step <= 5; ++step) {
        memset(&local, 0xab, sizeof local);
        memset(&shared, 0xff, sizeof shared);
        x[0] = (float)step;
        assert(pair_node_stage0_run(x, y, &local) == PAIR_OK);
        for (int i = 0; i < 10; ++i) assert(y[i] == (i % 2 ? 0 : step));
        assert(plain_run(y, z, &shared.plain) == PLAIN_OK);
        assert(pair_node_stage1_run(z, y, &local) == PAIR_OK);
        assert(pair_run(x, z, &shared.pair) == PAIR_OK);
        /* The DFT squared is a reversed input scaled by the frame length. */
        for (int i = 0; i < 10; ++i) {
            assert(fabsf(y[i] - 5*x[i]) < 0.00001f);
            assert(fabsf(z[i] - 5*x[i]) < 0.00001f);
        }
    }
    return 0;
}
""",
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="POSIX thread barriers"
)
@pytest.mark.parametrize("compiler", _COMPILERS)
def test_concurrent_scan_calls_use_disjoint_poisoned_workspaces(
    tmp_path: Path, compiler: str
) -> None:
    compile_onnx(
        _recurrence("Scan", length=19, copy="Identity"), tmp_path, prefix="walk"
    )
    _build(
        compiler,
        tmp_path,
        ("walk",),
        """
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <string.h>
#include "walk.h"

struct task {
    unsigned char before[16];
    walk_workspace_t workspace;
    unsigned char after[16];
    int seed;
    pthread_barrier_t *barrier;
};

static void *worker(void *opaque) {
    struct task *task = opaque;
    float initial[21], frames[19 * 21], result[21];
    for (int run = 0; run < 64; ++run) {
        memset(&task->workspace, run % 2 ? 0x7f : 0xff, sizeof task->workspace);
        for (int i = 0; i < 21; ++i) initial[i] = (float)(i + task->seed);
        for (int i = 0; i < 19 * 21; ++i) frames[i] = (float)(i / 21 + run + task->seed);
        int status = pthread_barrier_wait(task->barrier);
        assert(status == 0 || status == PTHREAD_BARRIER_SERIAL_THREAD);
        assert(walk_run(initial, frames, result, &task->workspace) == WALK_OK);
        for (int i = 0; i < 21; ++i) {
            assert(initial[i] == (float)(i + task->seed));
            assert(result[i] == initial[i] + 19*(9 + run + task->seed));
        }
    }
    return NULL;
}

int main(void) {
    struct task tasks[2];
    pthread_t workers[2];
    pthread_barrier_t barrier;
    assert(WALK_WORKSPACE_BYTES >= 21 * sizeof(float));
    assert(pthread_barrier_init(&barrier, NULL, 2) == 0);
    for (int i = 0; i < 2; ++i) {
        memset(&tasks[i], 0xa5, sizeof tasks[i]);
        tasks[i].seed = i ? -19 : 23;
        tasks[i].barrier = &barrier;
        assert(!pthread_create(&workers[i], NULL, worker, &tasks[i]));
    }
    for (int i = 0; i < 2; ++i) {
        assert(!pthread_join(workers[i], NULL));
        for (int j = 0; j < 16; ++j) {
            assert(tasks[i].before[j] == 0xa5 && tasks[i].after[j] == 0xa5);
        }
    }
    assert(!pthread_barrier_destroy(&barrier));
    return 0;
}
""",
        "-pthread",
    )
