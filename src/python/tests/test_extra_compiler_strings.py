import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness
from fnnx.extras.compilers.c.errors import HarnessError
from fnnx.extras.compilers.c.string_view import StringView


def _model(
    nodes: list[NodeProto],
    inputs: dict[str, tuple[int, list[int | str]]],
    outputs: dict[str, tuple[int, list[int | str]]],
    initializer: tuple[T, ...] = (),
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes,
            "words",
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in inputs.items()
            ],
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in outputs.items()
            ],
            initializer=list(initializer),
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def _run_c(compiler: str, source: Path) -> None:
    binary = source.with_suffix("")
    subprocess.run(
        [
            compiler,
            *harness.STRICT_FLAGS,
            "-pedantic-errors",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def _alias(extent: int | str) -> ModelProto:
    return _model([], {"x": (T.STRING, [extent])}, {"x": (T.STRING, [extent])})


def test_string_alias_runtime_batch_and_strided_input(tmp_path: Path) -> None:
    artifact = compile_onnx(_alias("batch"), tmp_path, runtime_dims={"batch": 8})
    assert artifact.report["entrypoint"]["inputs"][0]["bytes"] == 8 * ctypes.sizeof(
        StringView
    )
    native = artifact.load()
    values = np.array(["", "a\x00b", "a\x00", "🦊", "x" * 6000, "café"], object)
    for x in [values[::-1], values[:1], values[::2]]:
        np.testing.assert_array_equal(native.run(x=x)["x"], x)
    np.testing.assert_array_equal(
        native.run(x=["a\x00", "é".encode()])["x"], np.array(["a\x00", "é"], object)
    )


def test_equal_where_and_gather_borrow_inputs_and_constants(tmp_path: Path) -> None:
    data = np.array(["a\x00b", "a\x00", "", "é", "x" * 5000], object)
    model = _model(
        [
            helper.make_node("Equal", ["x", "constants"], ["mask"]),
            helper.make_node("Where", ["mask", "other", "constants"], ["chosen"]),
            helper.make_node("Gather", ["chosen", "order"], ["y"], axis=1),
        ],
        {"x": (T.STRING, [2, 1]), "other": (T.STRING, []), "order": (T.INT64, [3])},
        {"mask": (T.BOOL, [2, 5]), "y": (T.STRING, [2, 3])},
        (numpy_helper.from_array(data, "constants"),),
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.array([["a\x00"], ["a\x00b"]], object)
    order = np.array([1, 0, 4], np.int64)
    result = native.run(x=x, other="🍎", order=order)
    np.testing.assert_array_equal(result["mask"], x == data)
    np.testing.assert_array_equal(
        result["y"], np.where(x == data, "🍎", data)[:, order]
    )


@pytest.mark.parametrize("value", [None, 123, b"\xff", chr(0xD800)])
def test_bad_string_inputs_do_not_coerce(value: object, tmp_path: Path) -> None:
    native = compile_onnx(_alias(1), tmp_path).load()
    with pytest.raises(HarnessError):
        native.run(x=np.array([value], object))


def test_string_cast_fails_closed(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=T.INT64)],
        {"x": (T.STRING, [2])},
        {"y": (T.INT64, [2])},
    )
    with pytest.raises(CompileError, match="Cast.*STRING"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("clang", "gcc") if shutil.which(c)])
def test_string_headers_can_share_the_same_translation_unit(
    tmp_path: Path, compiler: str
) -> None:
    compile_onnx(_alias(1), tmp_path, prefix="copywords")
    data = np.array(["a\x00b"], object)
    model = _model(
        [helper.make_node("Equal", ["fnnx_string_view", "key"], ["y"])],
        {"fnnx_string_view": (T.STRING, [1])},
        {"y": (T.BOOL, [1])},
        (numpy_helper.from_array(data, "key"),),
    )
    compile_onnx(model, tmp_path, prefix="comparewords")
    source = tmp_path / "both.c"
    source.write_text(
        """
#define COPYWORDS_IMPLEMENTATION
#include "copywords.h"
#define COMPAREWORDS_IMPLEMENTATION
#include "comparewords.h"
int main(void) {
    copywords_workspace_t copy;
    comparewords_workspace_t compare;
    const unsigned char bytes[] = {'a',0,'b'};
    fnnx_string_view x = {bytes, sizeof(bytes)}, y;
    uint8_t equal;
    if (copywords_run(&x, &y, &copy) || comparewords_run(&y, &equal, &compare) || !equal) return 1;
    if (COMPAREWORDS_WEIGHTS_BYTES != sizeof(x) + sizeof(bytes)) return 2;
    x.data = NULL;
    if (copywords_run(&x, &y, &copy) == COPYWORDS_OK) return 3;
    x.length = 0;
    return copywords_run(&x, &y, &copy);
}
""",
        encoding="ascii",
    )
    _run_c(compiler, source)


def _encoder(node: NodeProto, output: int, shape: list[int | str]) -> ModelProto:
    model = _model([node], {"x": (T.STRING, [2, 3])}, {"y": (output, shape)})
    model.opset_import.append(helper.make_opsetid("ai.onnx.ml", 4))
    return model


@pytest.mark.parametrize("as_tensor", [True, False])
def test_label_encoder_null_bytes_duplicate_keys_and_default(
    as_tensor: bool, tmp_path: Path
) -> None:
    keys = ["a\x00b", "é", "a\x00", "", "é"]
    values = [1, 2, -3, 4, 50]
    if as_tensor:
        node = helper.make_node(
            "LabelEncoder",
            ["x"],
            ["y"],
            domain="ai.onnx.ml",
            keys_tensor=numpy_helper.from_array(np.array(keys, object)),
            values_tensor=numpy_helper.from_array(np.array(values, np.int64)),
            default_tensor=numpy_helper.from_array(np.array(-6, np.int64)),
        )
    else:
        node = helper.make_node(
            "LabelEncoder",
            ["x"],
            ["y"],
            domain="ai.onnx.ml",
            keys_strings=keys,
            values_int64s=values,
            default_int64=-6,
        )
    model = _encoder(node, T.INT64, [2, 3])
    first = compile_onnx(model, tmp_path / "one")
    second = compile_onnx(model, tmp_path / "two")
    assert first.header_path.read_bytes() == second.header_path.read_bytes()
    x = np.array([["a", "a\x00", "é"], ["a\x00b", "", "🦊"]], object)
    np.testing.assert_array_equal(
        first.load().run(x=x)["y"], [[-6, -3, 50], [1, 4, -6]]
    )


def test_label_encoder_requires_matching_table_lengths(tmp_path: Path) -> None:
    node = helper.make_node(
        "LabelEncoder",
        ["x"],
        ["y"],
        domain="ai.onnx.ml",
        keys_strings=["a", "b"],
        values_floats=[1.0],
    )
    with pytest.raises(CompileError):
        compile_onnx(_encoder(node, T.FLOAT, [2, 3]), tmp_path)


@pytest.mark.parametrize("zeros", [0, 1])
def test_one_hot_encoder_string_categories(zeros: int, tmp_path: Path) -> None:
    categories = ["", "e\x00", "e", "é"]
    node = helper.make_node(
        "OneHotEncoder",
        ["x"],
        ["y"],
        domain="ai.onnx.ml",
        cats_strings=categories,
        zeros=zeros,
    )
    model = _encoder(node, T.FLOAT, [2, 3, len(categories)])
    native = compile_onnx(model, tmp_path).load()
    x = np.array([["", "é", "e"], ["é", "e\x00", ""]], object)
    np.testing.assert_array_equal(
        native.run(x=x)["y"], x[..., None] == np.array(categories, object)
    )
    x[1, 2] = "absent"
    if not zeros:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x)
    else:
        np.testing.assert_array_equal(
            native.run(x=x)["y"], x[..., None] == np.array(categories, object)
        )


def test_string_constant_folding_preserves_trailing_nul(tmp_path: Path) -> None:
    values = np.array(["a\x00", "é", ""], object)
    model = _model(
        [
            helper.make_node(
                "Constant", [], ["a"], value=numpy_helper.from_array(values)
            ),
            helper.make_node("Constant", [], ["b"], value_strings=["a", "é", "\x00"]),
            helper.make_node("Equal", ["a", "b"], ["same"]),
        ],
        {},
        {"same": (T.BOOL, [3])},
    )
    out = compile_onnx(model, tmp_path).load().run({})["same"]
    np.testing.assert_array_equal(out, [False, True, False])


def test_concat_chain_flattens_borrowed_segments(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("StringConcat", ["x", "y"], ["first"]),
            helper.make_node("StringConcat", ["first", "suffix"], ["second"]),
            helper.make_node("StringConcat", ["second", "first"], ["joined"]),
        ],
        {"x": (T.STRING, ["batch", 1]), "y": (T.STRING, [3])},
        {"joined": (T.STRING, ["batch", 3])},
        (numpy_helper.from_array(np.array("☀\x00", object), "suffix"),),
    )
    artifact = compile_onnx(model, tmp_path, runtime_dims={"batch": 5})
    spec = artifact.report["entrypoint"]["outputs"][0]
    assert spec["string_parts"] == 5
    assert spec["view_count"] == 75
    assert spec["bytes"] == 75 * ctypes.sizeof(StringView)
    memory = artifact.report["memory"]
    assert memory["string_views"]["arena"] == 75
    assert memory["string_views"]["weights"] == 1
    assert memory["index_tables"]["entries"] == {"size_t": 9, "ptrdiff_t": 21}
    index_bytes = 9 * ctypes.sizeof(ctypes.c_size_t) + 21 * ctypes.sizeof(
        ctypes.c_ssize_t
    )
    assert memory["index_tables"]["host_bytes"] == index_bytes
    assert memory["weights_bytes"] == (
        ctypes.sizeof(StringView) + len("☀\x00".encode()) + index_bytes
    )
    native = artifact.load()
    y = np.array(["α", "", "long" * 3000], object)
    for count in (1, 5, 3):
        x = np.array([["a\x00"], [""], ["🐍"], ["a,b"], ["é"]], object)[:count]
        actual = native.run(x=x, y=y)["joined"]
        expected = np.array(
            [[a + b + "☀\x00" + a + b for b in y] for a in x[:, 0]], object
        )
        np.testing.assert_array_equal(actual, expected)


def test_concat_controls_memory_size_before_emission(tmp_path: Path) -> None:
    value = "x"
    nodes = []
    for number in range(65):
        output = f"x{number}"
        nodes.append(helper.make_node("StringConcat", [value, value], [output]))
        value = output
    model = _model(nodes, {"x": (T.STRING, [])}, {value: (T.STRING, [])})
    with pytest.raises(CompileError, match="view buffer"):
        compile_onnx(model, tmp_path)


def test_concat_rejects_nonsegment_aware_consumer(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("StringConcat", ["x", "x"], ["joined"]),
            helper.make_node("Gather", ["joined", "i"], ["y"]),
        ],
        {"x": (T.STRING, [3]), "i": (T.INT64, [1])},
        {"y": (T.STRING, [1])},
    )
    with pytest.raises(CompileError, match="segmented"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("clang", "gcc") if shutil.which(c)])
def test_string_concat_returns_caller_owned_slices(
    tmp_path: Path, compiler: str
) -> None:
    model = _model(
        [helper.make_node("StringConcat", ["x", "y"], ["z"])],
        {"x": (T.STRING, [2]), "y": (T.STRING, [])},
        {"z": (T.STRING, [2])},
    )
    artifact = compile_onnx(model, tmp_path)
    macro = artifact.report["entrypoint"]["outputs"][0]["macro"]
    source = tmp_path / "join.c"
    source.write_text(
        """
#define WORDS_IMPLEMENTATION
#include "words.h"
int main(void) {
    words_workspace_t workspace;
    const unsigned char a[] = {'a',0,'b'}, b[] = {0, 3};
    fnnx_string_view x[] = {{a, sizeof(a)}, {NULL, 0}};
    fnnx_string_view y = {b, sizeof(b)};
    fnnx_string_view result[OUTPUT_COUNT];
    if (OUTPUT_COUNT != 4 || OUTPUT_STRING_PARTS != 2) return 1;
    if (words_run(x, &y, result, &workspace)) return 2;
    if (result[0].data != a || result[0].length != sizeof(a)) return 3;
    if (result[1].data != b || result[1].length != sizeof(b)) return 4;
    if (result[2].length || result[3].data != b) return 5;
    return 0;
}
""".replace("OUTPUT", macro),
        encoding="ascii",
    )
    _run_c(compiler, source)


def _split_model(
    shape: list[int | str],
    width: int | str,
    *,
    delimiter: str | None = None,
    maxsplit: int | None = None,
) -> ModelProto:
    return _model(
        [
            helper.make_node(
                "StringSplit",
                ["x"],
                ["y", "counts"],
                delimiter=delimiter,
                maxsplit=maxsplit,
            )
        ],
        {"x": (T.STRING, shape)},
        {"y": (T.STRING, [*shape, width]), "counts": (T.INT64, shape)},
    )


@pytest.mark.parametrize("delimiter", ["", "🍏\x00", "::"])
@pytest.mark.parametrize("limit", [0, 1, 4])
def test_split_packs_slices_up_to_maxsplit(
    tmp_path: Path, delimiter: str, limit: int
) -> None:
    model = _split_model([2, 2], "fields", delimiter=delimiter, maxsplit=limit)
    native = compile_onnx(model, tmp_path).load()
    d = delimiter or " \n"
    for texts in (
        ["", d * 2, "é", "x\x00y"],
        [d + "x" + d * 2 + "y" + d, "𝄞", d, "a" + d + "b" + d + "c"],
        ["", "", "", ""],
    ):
        result = native.run(x=np.array(texts, object).reshape(2, 2))
        expected = [s.split(delimiter or None, limit) for s in texts]
        width = max(map(len, expected))
        padded = [fields + [""] * (width - len(fields)) for fields in expected]
        np.testing.assert_array_equal(
            result["y"], np.array(padded, object).reshape(2, 2, width)
        )
        np.testing.assert_array_equal(
            result["counts"], np.array(list(map(len, expected))).reshape(2, 2)
        )


def test_split_all_unicode_spaces_and_check_exact_width(tmp_path: Path) -> None:
    spaces = [chr(i) for i in range(0x110000) if chr(i).isspace()]
    text = "a".join(spaces) + "b\u200b\u2060"
    expected = text.split()
    native = compile_onnx(_split_model([], len(expected)), tmp_path).load()
    result = native.run(x=text)
    np.testing.assert_array_equal(result["y"], np.array(expected, object))
    assert result["counts"].shape == ()
    assert result["counts"].item() == len(expected)
    for wrong in ("too short", text + " x"):
        with pytest.raises(HarnessError):
            native.run(x=wrong)


def test_split_requires_a_proven_bound(tmp_path: Path) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_split_model([3], "fields", delimiter=":"), tmp_path)
    for limit in (-1, 2**63 - 1):
        with pytest.raises(CompileError, match="maxsplit"):
            compile_onnx(_split_model([3], "fields", maxsplit=limit), tmp_path)


def test_split_empty_tensor_needs_no_bound(tmp_path: Path) -> None:
    native = compile_onnx(_split_model([2, 0], "fields"), tmp_path).load()
    result = native.run(x=np.empty((2, 0), object))
    assert result["y"].shape == (2, 0, 0)
    assert result["counts"].shape == (2, 0)


def _match_model(pattern: str, extent: int) -> ModelProto:
    return _model(
        [helper.make_node("RegexFullMatch", ["x"], ["y"], pattern=pattern)],
        {"x": (T.STRING, [extent])},
        {"y": (T.BOOL, [extent])},
    )


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        r"(^|[^\w])\b(\w+-?){1,3}\b($|\W)",
        r"(?:🐍|[é-œ]+|.){0,3}?",
        r"\D+(\d{2,})?",
        r"([^a-z\d]|a[b-f]*\.)+",
        r"[\w.\-]{1,8}@(abc|def)\.net",
        r"((a?|b*)*)*",
        r"a?|\.\+\[\-",
        "é\x00b|a(\x00|🦊){2}",
        r"^a\B[b-z]$",
        r"(a|b){0}",
        r"[^\W\w]",
    ],
)
def test_regex_automaton_matches_full_codepoints(tmp_path: Path, pattern: str) -> None:
    rng = np.random.default_rng(128)
    alphabet = np.array(list("abc019.-éßš🐍\n\x00_"), object)
    texts = [
        "",
        "\x00",
        "a\x00",
        "aa",
        "ab",
        "é\x00b",
        "🦊",
        "a🦊\x00",
        "a.\x00",
        "a-b.",
        "x-5@abc.net",
        "abc",
        "☃a☃",
        ".+[-",
        "a\n",
        "\U0010ffff",
    ]
    texts.extend("".join(rng.choice(alphabet, size=n % 6)) for n in range(120))
    native = compile_onnx(_match_model(pattern, len(texts)), tmp_path).load()
    reference = re.compile(pattern, re.ASCII)
    expected = [reference.fullmatch(text) is not None for text in texts]
    np.testing.assert_array_equal(native.run(x=np.array(texts, object))["y"], expected)


def test_regex_linear_scratch_and_no_backtracking(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("RegexFullMatch", ["x"], ["a"], pattern=r"(a+)+b"),
            helper.make_node("RegexFullMatch", ["x"], ["b"], pattern=r"\s|\d|a+"),
        ],
        {"x": (T.STRING, [5])},
        {"a": (T.BOOL, [5]), "b": (T.BOOL, [5])},
    )
    native = compile_onnx(model, tmp_path).load()
    result = native.run(x=["a" * 10000, "aab", "\v", " ", "９"])
    np.testing.assert_array_equal(result["a"], [False, True, False, False, False])
    # RE2's ASCII whitespace class excludes vertical tab.
    np.testing.assert_array_equal(result["b"], [True, False, False, True, False])


@pytest.mark.parametrize(
    "pattern",
    [
        r"[z-a]",
        "(",
        ")",
        "[",
        "a**",
        "a{2,1}",
        "a{1001}",
        r"a(?=b)",
        r"(a)\1",
        r"\p{Greek}",
        r"[[:alpha:]]",
        "(?:a{100}){100}",
        "(?:(?:){1000}){1000}",
        "(" * 100 + "a" + ")" * 100,
    ],
)
def test_regex_rejects_unsupported_or_excessive_patterns(
    tmp_path: Path, pattern: str
) -> None:
    with pytest.raises(CompileError, match="RegexFullMatch"):
        compile_onnx(_match_model(pattern, 1), tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("clang", "gcc") if shutil.which(c)])
def test_regex_rejects_malformed_utf8_in_c(tmp_path: Path, compiler: str) -> None:
    compile_onnx(_match_model(".", 1), tmp_path)
    source = tmp_path / "unicode.c"
    source.write_text(
        """
#define WORDS_IMPLEMENTATION
#include "words.h"
int main(void) {
    words_workspace_t workspace;
    const unsigned char bytes[][4] = {
        {0xc2}, {0xe3,0x80}, {0xf0,0x90,0x80}, {0xc0,0x80},
        {0xe0,0x80,0x80}, {0xed,0xa0,0x80}, {0xf4,0x90,0x80,0x80},
        {0xe3,0x80,0x61}, {0xf4,0x8f,0xbf,0xbf}
    };
    const size_t lengths[] = {1,2,3,2,3,3,4,3,4};
    fnnx_string_view x;
    uint8_t y;
    for (size_t i = 0; i < 9; ++i) {
        x.data = bytes[i];
        x.length = lengths[i];
        if (i < 8) {
            if (words_run(&x, &y, &workspace) == WORDS_OK) return 1;
        } else if (words_run(&x, &y, &workspace) != WORDS_OK || !y) return 2;
    }
    return 0;
}
""",
        encoding="ascii",
    )
    _run_c(compiler, source)


def _normalizers() -> ModelProto:
    return _model(
        [
            helper.make_node("Equal", ["x", "x"], ["same"]),
            helper.make_node(
                "StringNormalizer",
                ["x"],
                ["upper"],
                case_change_action="UPPER",
                stopwords=["drop"],
                locale="C",
            ),
            helper.make_node(
                "StringNormalizer",
                ["x"],
                ["lower"],
                case_change_action="LOWER",
                stopwords=["DROP"],
                is_case_sensitive=1,
            ),
        ],
        {"x": (T.STRING, [3])},
        {
            "same": (T.BOOL, [3]),
            "upper": (T.STRING, ["n"]),
            "lower": (T.STRING, ["m"]),
        },
    )


def test_ascii_normalizers_borrow_distinct_output_storage(tmp_path: Path) -> None:
    artifact = compile_onnx(_normalizers(), tmp_path)
    for spec in artifact.report["entrypoint"]["outputs"][1:]:
        assert spec["string_encoding"] == "ascii"
        assert spec["string_bytes_bound_input"] == "x"
    native = artifact.load()
    result = native.run(x=["Drop", "a\x00B", ""])
    np.testing.assert_array_equal(result["upper"], np.array(["A\x00B", ""], object))
    np.testing.assert_array_equal(
        result["lower"], np.array(["drop", "a\x00b", ""], object)
    )
    np.testing.assert_array_equal(result["same"], [True] * 3)
    for x in (["DROP"] * 3, ["", "", ""], ["x Y", "a B" * 5000, "\x00"]):
        result = native.run(x=x)
        np.testing.assert_array_equal(
            result["upper"],
            np.array([s.upper() for s in x if s.lower() != "drop"] or [""], object),
        )
        np.testing.assert_array_equal(
            result["lower"],
            np.array([s.lower() for s in x if s != "DROP"] or [""], object),
        )
    with pytest.raises(HarnessError, match="ASCII"):
        native.run(x=["DROP", "π", "drop"])


def test_normalization_without_case_change_returns_views(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node(
                "StringNormalizer", ["x"], ["y"], stopwords=["No\x00", "A B"]
            )
        ],
        {"x": (T.STRING, [1, 4])},
        {"y": (T.STRING, [1, "kept"])},
    )
    artifact = compile_onnx(model, tmp_path)
    assert "string_buffer_parameter" not in artifact.report["entrypoint"]["outputs"][0]
    native = artifact.load()
    result = native.run(x=[["nO\x00", "NO", "a b", "a b c"]])
    np.testing.assert_array_equal(result["y"], np.array([["NO", "a b c"]], object))
    with pytest.raises(HarnessError):
        native.run(x=[["🍏", "NO", "a b", "a b c"]])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("locale", "tr_TR"),
        ("stopwords", ["café"]),
        ("case_change_action", "TITLE"),
        ("is_case_sensitive", 2),
    ],
)
def test_normalization_rejects_unsupported_attributes(
    tmp_path: Path, name: str, value: str | list[str] | int
) -> None:
    model = _model(
        [helper.make_node("StringNormalizer", ["x"], ["y"])],
        {"x": (T.STRING, [2])},
        {"y": (T.STRING, [2])},
    )
    model.graph.node[0].attribute.append(helper.make_attribute(name, value))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_case_change_cannot_escape_an_intermediate(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node(
                "StringNormalizer", ["x"], ["y"], case_change_action="LOWER"
            ),
            helper.make_node("Equal", ["y", "x"], ["same"]),
        ],
        {"x": (T.STRING, [2])},
        {"same": (T.BOOL, [2]), "y": (T.STRING, [2])},
    )
    with pytest.raises(CompileError, match="terminal"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("clang", "gcc") if shutil.which(c)])
def test_normalizer_query_and_insufficient_storage_are_atomic(
    tmp_path: Path, compiler: str
) -> None:
    compile_onnx(_normalizers(), tmp_path)
    source = tmp_path / "buffers.c"
    source.write_text(
        """
#define WORDS_IMPLEMENTATION
#include "words.h"
int main(void) {
    words_workspace_t workspace;
    const unsigned char a[] = {'a',0,'B'}, drop[] = "drop", bad[] = {0x80};
    fnnx_string_view x[] = {{drop,4}, {a,3}, {NULL,0}}, u[3], l[3];
    fnnx_string_buffer upper = {NULL,0,0}, lower = {NULL,0,0};
    unsigned char ub[7] = {135}, lb[7] = {136};
    uint8_t same[3] = {55};
    size_t nu = 9, nl = 9, bound;
    if (fnnx_string_bytes_bound(x, 3, &bound) || bound != 7) return 1;
    if (words_run(x, NULL, NULL, NULL, NULL, NULL, &upper, &lower, &workspace)) return 2;
    if (upper.required != 3 || lower.required != 7) return 3;
    if (!words_run(x, same, u, l, &nu, &nl, NULL, &lower, &workspace)) return 4;
    upper.data = ub;
    upper.capacity = bound;
    if (!words_run(x, same, u, l, &nu, &nl, &upper, &lower, &workspace)) return 5;
    lower.data = lb;
    lower.capacity = 6;
    upper.required = 123;
    if (!words_run(x, same, u, l, &nu, &nl, &upper, &lower, &workspace)) return 6;
    if (same[0] != 55 || *ub != 135 || *lb != 136 || nu != 9 || nl != 9 || upper.required != 123) return 7;
    lower.capacity = 7;
    if (!words_run(x, NULL, u, l, &nu, &nl, &upper, &lower, &workspace)) return 8;
    if (!words_run(x, same, u, l, NULL, &nl, &upper, &lower, &workspace)) return 9;
    if (!words_run(x, same, u, l, &nu, &nl, &upper, &upper, &workspace)) return 10;
    if (words_run(x, same, u, l, &nu, &nl, &upper, &lower, &workspace)) return 11;
    if (nu != 2 || nl != 3 || !same[0]) return 12;
    if (u[0].data != ub || u[0].length != 3 || u[1].length != 0) return 13;
    if (l[1].data != lb+4 || l[1].length != 3 || l[2].length != 0) return 14;
    if (ub[0] != 'A' || ub[1] || ub[2] != 'B' || lb[6] != 'b') return 15;
    x[0].data = bad;
    x[0].length = 1;
    if (!words_run(x, same, u, l, &nu, &nl, &upper, &lower, &workspace)) return 16;
    x[0].length = SIZE_MAX;
    if (!fnnx_string_bytes_bound(x, 3, &bound)) return 17;
    return 0;
}
""",
        encoding="ascii",
    )
    _run_c(compiler, source)


def test_normalization_uses_actual_runtime_extents(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node(
                "StringNormalizer",
                ["x"],
                ["y"],
                case_change_action="UPPER",
                stopwords=["drop"],
            )
        ],
        {"x": (T.STRING, ["batch"])},
        {"y": (T.STRING, ["kept"])},
    )
    native = compile_onnx(model, tmp_path, runtime_dims={"batch": 8}).load()
    for x in (["drop"], ["a", "Drop", "be"], ["q"] * 8):
        expected = [s.upper() for s in x if s.lower() != "drop"] or [""]
        np.testing.assert_array_equal(native.run(x=x)["y"], np.array(expected, object))


def test_normalization_empty_input_and_invalid_static_extent(tmp_path: Path) -> None:
    for count, width in ((0, 1), (3, 2)):
        model = _model(
            [
                helper.make_node(
                    "StringNormalizer", ["x"], ["y"], case_change_action="LOWER"
                )
            ],
            {"x": (T.STRING, [count])},
            {"y": (T.STRING, [width])},
        )
        native = compile_onnx(model, tmp_path / str(count)).load()
        if count:
            with pytest.raises(HarnessError, match="output shape"):
                native.run(x=["A"] * count)
        else:
            np.testing.assert_array_equal(native.run(x=[])["y"], np.array([""], object))
