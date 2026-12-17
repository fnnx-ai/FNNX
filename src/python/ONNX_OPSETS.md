# ONNX compatibility of the FNNX C compiler

The compiler supports a subset of **standard ONNX opsets 1–28** and **ai.onnx.ml opsets 1–5**. The highest import available at export time also depends on the installed `onnx` package. ONNX 1.16.2 supplies standard schemas through 21, 1.22.0 through 27 and 1.23.2 through 28. No ONNX package is needed on the target device.

Each model declares an [opset per domain](https://onnx.ai/onnx/repo-docs/Versioning.html). Cgen selects the operator revision in effect at that import. For example, an opset 5 model uses the original one-way broadcasting rules for `Add`, while opset 7 uses multidirectional broadcasting. Cgen uses opset 1 for IR 1 and 2 models that omit imports and keeps explicit imports when present. Newer models must declare their imports.

## Native operators

Each row lists the operators first available at that import. They remain available through the tested upper bound of that domain. A missing row means the set of names stayed the same. Operator signatures can still change. Counts exclude separate control-flow lowering, constant folding and ONNX function expansion.

### Standard ONNX

| First opset | Total | Added operators |
|---:|---:|---|
| 1 | 86 | Abs, Add, And, ArgMax, ArgMin, AveragePool, BatchNormalization, Cast, Ceil, Clip, Concat, Conv, ConvTranspose, DepthToSpace, Div, Dropout, Elu, Equal, Exp, Flatten, Floor, GRU, Gather, Gemm, GlobalAveragePool, GlobalLpPool, GlobalMaxPool, Greater, HardSigmoid, Hardmax, Identity, InstanceNormalization, LRN, LSTM, LeakyRelu, Less, Log, LogSoftmax, LpNormalization, LpPool, MatMul, Max, MaxPool, MaxRoiPool, Mean, Min, Mul, Neg, Not, Or, PRelu, Pad, Pow, RNN, Reciprocal, ReduceL1, ReduceL2, ReduceLogSum, ReduceLogSumExp, ReduceMax, ReduceMean, ReduceMin, ReduceProd, ReduceSum, ReduceSumSquare, Relu, Reshape, Selu, Sigmoid, Slice, Softmax, Softplus, Softsign, SpaceToDepth, Split, Sqrt, Squeeze, Sub, Sum, Tanh, Tile, TopK, Transpose, Unsqueeze, Upsample, Xor |
| 7 | 92 | Acos, Asin, Atan, Cos, Sin, Tan |
| 8 | 93 | Expand |
| 9 | 111 | Acosh, Asinh, Atanh, Compress, Cosh, Erf, EyeLike, IsNaN, MaxUnpool, MeanVarianceNormalization, NonZero, OneHot, Scatter, Shrink, Sign, Sinh, TfIdfVectorizer, Where |
| 10 | 125 | ConvInteger, DequantizeLinear, IsInf, MatMulInteger, Mod, NonMaxSuppression, QLinearConv, QLinearMatMul, QuantizeLinear, Resize, ReverseSequence, RoiAlign, StringNormalizer, ThresholdedRelu |
| 11 | 136 | BitShift, CumSum, Det, GatherElements, GatherND, Range, Round, ScatterElements, ScatterND, SplitToSequence, Unique |
| 12 | 141 | Celu, Einsum, GreaterOrEqual, LessOrEqual, SoftmaxCrossEntropyLoss |
| 14 | 142 | Trilu |
| 16 | 143 | GridSample |
| 17 | 147 | DFT, LayerNormalization, MelWeightMatrix, STFT |
| 18 | 153 | BitwiseAnd, BitwiseNot, BitwiseOr, BitwiseXor, Col2Im, GroupNormalization |
| 19 | 154 | DeformConv |
| 20 | 160 | AffineGrid, Gelu, ImageDecoder, RegexFullMatch, StringConcat, StringSplit |
| 23 | 163 | Attention, RMSNormalization, RotaryEmbedding |
| 24 | 164 | TensorScatter |
| 26 | 166 | BitCast, CumProd |
| 27 | 167 | LinearAttention |

### ai.onnx.ml

| First opset | Total | Added operators |
|---:|---:|---|
| 1 | 14 | ArrayFeatureExtractor, Binarizer, FeatureVectorizer, Imputer, LabelEncoder, LinearClassifier, LinearRegressor, Normalizer, OneHotEncoder, SVMClassifier, SVMRegressor, Scaler, TreeEnsembleClassifier, TreeEnsembleRegressor |
| 5 | 15 | TreeEnsemble |

## Limits for export

- The C99 header uses a planned, caller-owned workspace. Initializers can be stored in read-only memory. Tensor extents must be fixed, inferred or covered by supported runtime bounds. Shapes that can grow without a known maximum are unsupported.
- A registered name covers supported dtypes, shapes, modes and input combinations. For instance, early `BatchNormalization` requires spatial inference with supplied statistics. `Dropout` at opsets 1–6 requires `is_test=1`. The first `QuantizeLinear` and `DequantizeLinear` schemas take one scale for the tensor. `LabelEncoder` supports numeric results and rejects ambiguous legacy duplicate keys.
- `If` and `Loop` are tested from opset 1. Runtime `If` branches must agree on output layouts. A constant predicate can select a branch at compile time. Loop-carried state must retain its layout, and scan outputs need a fixed or supported bounded extent.
- `Scan` starts at opset 8. The batch-major version requires matching batch and time extents and does not accept `sequence_lens`. From opset 9, inputs can have independent axes and directions with a common sequence length. Negative axes are supported from opset 11. Body operators must be supported at the enclosing import.
- The model compiler can reject dynamic output sizes, unsupported strings or low-precision conversions, stochastic operations and obsolete experimental operators. A successful export only applies to that graph and its declared input contract. Compare outputs on representative production inputs before deploying.

## Running the checks

From `src/python`, with a C99 compiler available, run the numerical matrix and control-flow tests using the ONNX package of interest.

```sh
uv run --python 3.12 --frozen --extra test-essential --extra core --extra compiler --with onnx==1.23.2 --with onnxruntime==1.28.0 python -m pytest -q \
  tests/test_extra_compiler_opsets.py tests/test_extra_compiler_if.py \
  tests/test_extra_compiler_loop.py tests/test_extra_compiler_scan.py
```

With ONNX 1.23.2 the matrix executes 3,707 standard and 71 ML operator/import combinations, plus all 140 mixed-domain pairs. Other rows check rejection before an operator exists. The numerical comparisons use the ONNX reference evaluator, ONNX Runtime with the same operator revision, or independent NumPy examples where the evaluators lack the required historical behavior. Separate tests exercise revision-specific attributes, invalid inputs, numerical edge cases and multistep graphs.

For the earliest official cases, put the original [ONNX 1.0.0](https://pypi.org/project/onnx/1.0.0/#files) and [ONNX 1.1.1](https://pypi.org/project/onnx/1.1.1/#files) source archives in one directory. Keep the original `.tar.gz` filenames. The optional module verifies their hashes and reads only fixture data.

```sh
FNNX_ONNX_ARCHIVES=/path/to/archives uv run --python 3.12 --frozen --extra test-essential --extra core --extra compiler \
  python -m pytest -q -rx tests/test_extra_compiler_historical.py
```

Those archives contain serialized graphs and standalone nodes. Only standalone nodes need a wrapper, which uses the corresponding release default of opset 2 or 4. The release runners compared values with relative tolerance 0.001 and zero absolute tolerance. They did not require matching output dtypes. Under those rules 78 of 78 and 260 of 265 cases pass. The five known compile failures are two graphs with incompatible element types and three early experimental `ThresholdedRelu` nodes. The first standardized `ThresholdedRelu` schema is at opset 10. With modern dtype checks, four `Hardmax` examples and one `TopK` example also fail in 1.1.1.

The separate `tests/conformance` ledger is pinned to ONNX 1.22.x. A release suite includes models with many different imports, so its score measures those fixtures and cannot establish complete support for a particular opset.
