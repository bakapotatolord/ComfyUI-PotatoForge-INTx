# ComfyUI-PotatoForge-INT6

ComfyUI-PotatoForge-INT6 adds support for PotatoForge's packed rowwise INT6
checkpoint format (`int6_rowwise`) to ComfyUI. It is a loader extension, not a
workflow node: install it, restart ComfyUI, then load an INT6 checkpoint as
usual.

This extension only loads existing packed `int6_rowwise` checkpoints; it does
not quantize or convert models. Create compatible checkpoints with
[PotatoForge Quantization](https://github.com/bakapotatolord/potatoforge-quantization).

## Install

Run this from ComfyUI's `custom_nodes` directory to clone it:

```powershell
git clone https://github.com/bakapotatolord/ComfyUI-PotatoForge-INT6.git
```

Restart ComfyUI afterwards. There is no node to add to a workflow and no
startup flag for ordinary use.

The extension has no separate installer. It uses the ComfyUI Python environment
and the ComfyUI and Comfy Kitchen packages provided by the running installation.
Update this node alongside ComfyUI if Comfy changes its quantized-layout APIs.

## Checkpoint support

The loader recognizes the packed rowwise INT6 marker:

```json
{"format":"int6_rowwise"}
```

ConvRot checkpoints use the same format with this marker:

```json
{"format":"int6_rowwise","convrot":true,"convrot_groupsize":256}
```

The extension validates storage shape, scales, and metadata while loading.

## Runtime paths and compatibility

The node does not make a checkpoint unusable just because a native CUDA binary
is absent. It selects the best correct path for each Linear call:

```text
packed W6 checkpoint
  -> packaged CUDA 12.8 native decoder, when present and supported
  -> matching legacy ATen decoder, when present
  -> Torch W6 decoder otherwise
  -> Comfy Kitchen INT8 linear, when that call is supported
  -> reconstructed-weight torch.nn.functional.linear otherwise
```

The last path is slower, but it is the correctness fallback. A warning that no
matching prebuilt was found therefore means that acceleration is unavailable;
it does not mean the checkpoint is unsupported.

A packaged `.pyd` is loaded only when its exact Windows, Torch, CUDA, and GPU
architecture requirements match the running environment. Other runtimes use
the fallback chain above.

## Native CUDA backend

PotatoForge includes a precompiled Windows x64 CUDA backend for INT6 inference.
It supports NVIDIA GPUs with SM75/Turing and newer. Users do not need to
install CUDA Toolkit, `nvcc`, Visual Studio, or Torch headers. If the native
DLL cannot load, PotatoForge falls back automatically to the legacy ATen
extension and then the Torch/reference path.

The native ABI remains independent of Torch, ATen, Python, and pybind11.
`native.py` owns tensor validation, output allocation, and the current PyTorch
CUDA stream; `native_cuda/potatoforge_cuda.cu` only receives raw pointers and
launches the decoder through the C ABI.

Set this developer override to force the legacy ATen path:

```powershell
$env:POTATOFORGE_NATIVE_CUDA = "0"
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
not require Torch headers, pybind11, or Python headers. Add `--ptx` for the
standard release candidate to embed one base `compute_100` PTX fallback; it
adds a future-SM JIT path without adding architecture-specific PTX variants.
The known SM cubins remain the normal path.

The release DLL is tracked at `native_cuda/potatoforge_cuda.dll`. Maintainer
build outputs under `native_cuda/build/` remain ignored; copy a verified
release artifact there only when preparing a release package.

The native path can be tested explicitly with:

```powershell
$env:POTATOFORGE_NATIVE_CUDA = "1"
$env:POTATOFORGE_CUDA_LIBRARY = "native_cuda\build\potatoforge_cuda_ptx.dll"
```

It tries the native library, then preserves the existing exact-runtime `.pyd`
path and Torch fallback. The loader never selects this DLL from
`torch.version.cuda`; the native binary is selected by its path and ABI
version. Run the overhead and old-vs-new measurements with:

```powershell
python benchmark_native_cuda.py --mode all --native-library native_cuda\build\potatoforge_cuda.dll
```

The native API is versioned at ABI 1 and returns status codes instead of
throwing across the DLL boundary. It launches on the caller's stream and does
not synchronize or allocate device memory. `record_stream()` is not added for
the normal same-current-stream path; callers using side streams must preserve
the usual PyTorch stream ordering and lifetime rules.

The runtime-API implementation is deliberate: with a static CUDA runtime the
library still needs the NVIDIA driver (`nvcuda.dll`) but not a user-installed
CUDA toolkit. The Driver API could remove more runtime surface, but would add
manual module loading and lifecycle code without helping this one-kernel
prototype.

### Included prebuilt

This checkout includes one Windows x64 native release DLL:

```text
CUDA toolkit:  12.8
Runtime:       static CUDA and MSVC runtimes
GPU images:    SM75;SM80;SM86;SM89;SM90;SM100;SM120
PTX fallback:  compute_100
ABI:           1
SHA-256:       046321D991041D4644F02DC2622CB0CEAE0F97381072AF5C2EF33F11CD6576E0
```

The legacy exact-runtime `.pyd` remains in the package as a transitional
fallback while additional installations are validated. It is not a second
long-term native implementation target.

## Troubleshooting

| Message or symptom                  | Meaning and action                                                                                                                                                      |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `No matching W6 CUDA prebuilt`      | Expected when the installed Torch/CUDA/GPU does not match a shipped artifact. The node uses the Torch decoder; add a tested prebuilt only if native decoding is needed. |
| `W6 CUDA Kitchen path unavailable`  | Kitchen could not run that shape or call. That shape falls back to reconstructed weights while other shapes can still use Kitchen.                                      |
| Slow generation                     | Confirm whether the native decoder and Kitchen path are active before comparing timings. The Torch/reconstructed-weight fallback trades speed for broad correctness.    |
| `Missing INT6 rowwise weight scale` | The checkpoint is incomplete or does not follow the storage contract above.                                                                                             |
| ConvRot validation error            | Ensure the marker has `convrot: true`, `convrot_groupsize: 256`, and a compatible input width.                                                                          |
