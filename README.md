# ComfyUI-PotatoForge-INTx (deprecated)

> [!WARNING]
> **This extension is deprecated.** ComfyUI now supports W5A8 and W6A8 natively, so new checkpoints don't need a custom node.
>
> - **INT5 or INT6:** use W5A8 or W6A8 instead. W6A8 is far better than the INT6 format here.
> - **INT7:** use W6A8 or INT8 ConvRot instead.
>
> You can make these with [PotatoForge Quantization](https://github.com/bakapotatolord/potatoforge-quantization). You only need this extension for existing INT5, INT6 and INT7 rowwise checkpoints, and it may stop working with future ComfyUI updates.

ComfyUI-PotatoForge-INTx loads PotatoForge's packed rowwise W5, W6, and W7
checkpoint formats (`int5_rowwise`, `int6_rowwise`, and `int7_rowwise`) in
ComfyUI. It is a loader extension, not a workflow node: install it, restart
ComfyUI, then load the checkpoint as usual.

This extension only loads existing packed rowwise checkpoints; it does not
quantize or convert models. Create compatible checkpoints with
[PotatoForge Quantization](https://github.com/bakapotatolord/potatoforge-quantization).

## Install

Run this from ComfyUI's `custom_nodes` directory to clone it:

```powershell
git clone https://github.com/bakapotatolord/ComfyUI-PotatoForge-INTx.git
```

Restart ComfyUI afterwards. There is no node to add to a workflow and no
startup flag for ordinary use.

The extension has no separate installer. It uses the ComfyUI Python environment
and the ComfyUI and Comfy Kitchen packages provided by the running installation.
Update this node alongside ComfyUI if Comfy changes its quantized-layout APIs.

## Checkpoint support

The loader recognizes these packed rowwise markers:

```json
{"format":"int5_rowwise"}
```

```json
{"format":"int6_rowwise"}
```

```json
{"format":"int7_rowwise"}
```

INT5 stores eight signed 5-bit values in five bytes, so its logical input
width must be divisible by 8 and its packed storage is `[N, 5K/8]` `uint8`.
INT6 remains four signed 6-bit values in three bytes with `[N, 3K/4]`
storage. INT7 stores eight signed 7-bit values in seven bytes with `[N, 7K/8]`
storage; its logical input width must be divisible by 8. All three formats use
one positive finite FP32 scale per output row.

ConvRot checkpoints use the existing fixed group size of 256:

```json
{"format":"int5_rowwise","convrot":true,"convrot_groupsize":256}
```

```json
{"format":"int6_rowwise","convrot":true,"convrot_groupsize":256}
```

```json
{"format":"int7_rowwise","convrot":true,"convrot_groupsize":256}
```

Plain INT6 rowwise and INT6 ConvRot use the same `int6_rowwise` marker; there
is no separate `int6_convrot` runtime format. INT7 decodes the signed range
`[-64, 63]` and also requires an input width divisible by 256 for ConvRot.

The extension validates storage shape, scales, and metadata while loading.

## Runtime paths and compatibility

The node does not make a checkpoint unusable just because a native CUDA binary
is absent. It selects the best correct path for each Linear call:

```text
packed W5/W6/W7 checkpoint
  -> packaged CUDA native W5/W6/W7 decoder, when present and supported
  -> Torch/reference decoder otherwise
  -> Comfy Kitchen INT8 linear, when that call is supported
  -> reconstructed-weight torch.nn.functional.linear otherwise
```

The last path is slower, but it is the correctness fallback. A warning that no
native CUDA library was found therefore means that native acceleration is
unavailable; it does not mean the checkpoint is unsupported.

## Native CUDA backend

PotatoForge includes a precompiled Windows x64 CUDA backend for packed rowwise
W5/W6/W7 inference. It supports NVIDIA GPUs with SM75/Turing and newer. Users do
not need to install CUDA Toolkit, `nvcc`, Visual Studio, or Torch headers. If
the native DLL cannot load, `auto` falls back to the Torch/reference path.

The native ABI remains independent of Torch and Python bindings.
`native.py` owns tensor validation, output allocation, and the current PyTorch
CUDA stream; `native_cuda/potatoforge_cuda.cu` only receives raw pointers and
launches the decoder through the C ABI.

Select the production backend with this developer/runtime setting:

```powershell
$env:POTATOFORGE_INT6_BACKEND = "auto"       # default: native, then reference
# $env:POTATOFORGE_INT6_BACKEND = "native"   # require native; error on failure
# $env:POTATOFORGE_INT6_BACKEND = "reference" # force Torch/reference
```

### Developer build

The build script is for maintainers only. Normal users should use the shipped
DLL and do not need a local CUDA Toolkit installation.

Build it with the CUDA toolkit used for the experiment:

```powershell
python build_native_cuda.py --nvcc "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
```

The default targets are SM75, SM80, SM86, SM89, SM90, SM100, and SM120. The
build statically links the CUDA runtime and, on Windows, the MSVC CRT; it does
not require Torch or Python headers. Add `--ptx` for the standard release
candidate to embed one base `compute_100` PTX fallback. The known SM cubins
remain the normal path.

The release DLL is tracked at `native_cuda/potatoforge_cuda.dll`. Maintainer
build outputs under `native_cuda/build/` remain ignored; copy a verified
release artifact there only when preparing a release package.

The native path can be tested explicitly with:

```powershell
$env:POTATOFORGE_INT6_BACKEND = "native"
$env:POTATOFORGE_CUDA_LIBRARY = "native_cuda\build\potatoforge_cuda_ptx.dll"
```

The loader never selects this DLL from `torch.version.cuda`; the native binary
is selected by its path and ABI version. Run the maintainer benchmark with:

```powershell
python benchmark_native_cuda.py --format int6 --native-library native_cuda\build\potatoforge_cuda.dll
# Use --format int5 or --format int7 to measure another decoder.
```

The native API is versioned at ABI 3 and exports
`potatoforge_unpack_int5`, `potatoforge_unpack_int6`, and
`potatoforge_unpack_int7`. It returns status codes instead of throwing across
the DLL boundary, launches on the caller's stream, and does not synchronize or
allocate device memory. `record_stream()` is not added for the normal
same-current-stream path; callers using side streams must preserve the usual
PyTorch stream ordering and lifetime rules.

The runtime-API implementation is deliberate: with a static CUDA runtime the
library still needs the NVIDIA driver (`nvcuda.dll`) but not a user-installed
CUDA toolkit.

### Included release DLL

This checkout includes one Windows x64 native release DLL:

```text
CUDA toolkit:  12.8
Runtime:       static CUDA and MSVC runtimes
GPU images:    SM75;SM80;SM86;SM89;SM90;SM100;SM120
PTX fallback:  compute_100
ABI:           3
SHA-256:       BB1D1699381DA2C087A19A6A6503473693564EE50AC2A68F67883D807EBB5370
```

## Troubleshooting

| Message or symptom | Meaning and action |
| --- | --- |
| `PotatoForge native CUDA backend unavailable` | In `auto`, the node uses the Torch/reference decoder. In `native`, the error is returned so the missing or incompatible DLL can be fixed. |
| `W5/W6/W7 CUDA Kitchen path unavailable` | Kitchen could not run that shape or call. That shape falls back to reconstructed weights while other shapes can still use Kitchen. |
| Slow generation | Confirm whether the native decoder and Kitchen path are active before comparing timings. The Torch/reconstructed-weight fallback trades speed for broad correctness. |
| `Missing INT5/INT6/INT7 rowwise weight scale` | The checkpoint is incomplete or does not follow the storage contract above. |
| ConvRot validation error | Ensure the marker has `convrot: true`, `convrot_groupsize: 256`, and a compatible input width. |
