"""Measure standalone FFI overhead and compare the old/new INT6 unpack paths."""

from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from native import NativeCudaLibrary, load_native_cuda_library, unpack_int6


DEFAULT_SHAPES = (
    (11520, 3840),
    (10240, 3840),
    (3840, 10240),
    (16384, 6144),
    (6144, 16384),
    (6144, 6144),
    (1536, 6144),
)
NODE_ROOT = Path(__file__).resolve().parent
OLD_CUDA_SOURCES = [
    str(NODE_ROOT / "int6_unpack.cpp"),
    str(NODE_ROOT / "int6_unpack.cu"),
]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _measure_batches(
    operation: Callable[[], object],
    iterations: int,
    sample_count: int = 100,
) -> dict[str, float]:
    batch_size = max(1, iterations // sample_count)
    samples: list[float] = []
    remaining = iterations
    while remaining:
        count = min(batch_size, remaining)
        start = time.perf_counter_ns()
        for _ in range(count):
            operation()
        samples.append((time.perf_counter_ns() - start) / count / 1_000.0)
        remaining -= count
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.fmean(samples),
        "p95_us": _percentile(samples, 0.95),
    }


def _print_measurements(measurements: Iterable[tuple[str, dict[str, float]]]) -> None:
    print("measurement                         median us   mean us   p95 us")
    for name, values in measurements:
        print(
            f"{name:<35} {values['median_us']:>10.3f}"
            f" {values['mean_us']:>9.3f} {values['p95_us']:>8.3f}"
        )


def _benchmark_ffi(library: NativeCudaLibrary, device: torch.device, iterations: int) -> None:
    packed = torch.empty((1, 3), dtype=torch.uint8, device=device)
    output = torch.empty((1, 3), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream(device)
    raw_noop = library._library.potatoforge_noop
    null = ctypes.c_void_p()
    zero = ctypes.c_uint32(0)

    def python_call() -> None:
        return None

    def raw_ffi_call() -> None:
        raw_noop(null, null, zero, null)

    def data_ptr_call() -> None:
        packed.data_ptr()

    def stream_call() -> None:
        torch.cuda.current_stream(device)

    def combined_call() -> None:
        library.noop_tensors(packed, output)

    measurements = [
        ("Python function call", _measure_batches(python_call, iterations)),
        ("ctypes raw noop", _measure_batches(raw_ffi_call, iterations)),
        ("tensor.data_ptr()", _measure_batches(data_ptr_call, iterations)),
        ("torch.cuda.current_stream()", _measure_batches(stream_call, iterations)),
        ("combined Torch + ctypes wrapper", _measure_batches(combined_call, iterations)),
    ]
    print(f"FFI benchmark device={device}, iterations={iterations}")
    print(f"stream pointer={int(stream.cuda_stream)}")
    _print_measurements(measurements)


def _parse_shape(value: str) -> tuple[int, int]:
    try:
        rows, columns = value.lower().split("x", 1)
        shape = (int(rows), int(columns))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape must be N x K, for example 11520x3840") from error
    if shape[0] <= 0 or shape[1] <= 0 or shape[1] % 4:
        raise argparse.ArgumentTypeError("shape dimensions must be positive and K divisible by 4")
    return shape


def _reference_decode(packed: torch.Tensor) -> torch.Tensor:
    rows = packed.shape[0]
    groups = packed.shape[1] // 3
    values = packed.to(torch.int32).reshape(rows, groups, 3)
    word = values[:, :, 0] | (values[:, :, 1] << 8) | (values[:, :, 2] << 16)
    unsigned = torch.stack(
        (
            word & 0x3F,
            (word >> 6) & 0x3F,
            (word >> 12) & 0x3F,
            (word >> 18) & 0x3F,
        ),
        dim=-1,
    ).reshape(rows, groups * 4)
    return torch.where(unsigned < 32, unsigned, unsigned - 64).to(torch.int8)


def _measure_host(operation: Callable[[], torch.Tensor], warmup: int, iterations: int) -> float:
    result = None
    for _ in range(warmup):
        result = operation()
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iterations):
        result = operation()
    torch.cuda.synchronize()
    del result
    return (time.perf_counter_ns() - start) / iterations / 1_000_000.0


def _measure_device(operation: Callable[[], torch.Tensor], warmup: int, iterations: int) -> float:
    result = None
    for _ in range(warmup):
        result = operation()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        result = operation()
    end.record()
    end.synchronize()
    del result
    return start.elapsed_time(end) / iterations


def _load_old_unpack(path: str | None):
    if path:
        torch.ops.load_library(path)
    try:
        return torch.ops.potatoforge_int6.unpack
    except (AttributeError, RuntimeError):
        return None


def _build_old_unpack(verbose: bool) -> None:
    from torch.utils.cpp_extension import load

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    build_directory = NODE_ROOT / ".validation" / "old_aten_build"
    build_directory.mkdir(parents=True, exist_ok=True)
    load(
        name="potatoforge_int6_old_benchmark",
        sources=OLD_CUDA_SOURCES,
        extra_cflags=["/Zc:preprocessor"],
        extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
        with_cuda=True,
        is_python_module=False,
        verbose=verbose,
        build_directory=str(build_directory),
    )


def _benchmark_unpack(
    library: NativeCudaLibrary,
    old_unpack,
    device: torch.device,
    shapes: list[tuple[int, int]],
    warmup: int,
    iterations: int,
) -> None:
    print("\nINT6 unpack benchmark")
    print("shape                 old device   new device   old host   new host   exact")
    for rows, columns in shapes:
        packed = torch.randint(
            0,
            256,
            (rows, columns // 4 * 3),
            dtype=torch.uint8,
            device=device,
        ).contiguous()
        reference = _reference_decode(packed)
        new_operation = lambda: unpack_int6(packed, library)
        new_result = new_operation()
        torch.cuda.synchronize(device)
        exact = torch.equal(new_result, reference)
        old_result = None
        old_device = old_host = float("nan")
        if old_unpack is not None:
            old_operation = lambda: old_unpack(packed)
            old_result = old_operation()
            torch.cuda.synchronize(device)
            exact = exact and torch.equal(old_result, new_result)
            old_device = _measure_device(old_operation, warmup, iterations)
            old_host = _measure_host(old_operation, warmup, iterations)
        new_device = _measure_device(new_operation, warmup, iterations)
        new_host = _measure_host(new_operation, warmup, iterations)
        print(
            f"{rows:>5}x{columns:<10} {old_device:>11.3f} ms"
            f" {new_device:>11.3f} ms {old_host:>10.3f} ms"
            f" {new_host:>10.3f} ms {'yes' if exact else 'NO'}"
        )
        del packed, reference, new_result, old_result
        torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ffi", "unpack", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--old-library", help="existing ATen `.pyd` to load for comparison")
    parser.add_argument(
        "--build-old",
        action="store_true",
        help="build the existing ATen extension in the project validation directory",
    )
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--native-library", help="standalone DLL/.so path")
    parser.add_argument(
        "--shape",
        dest="shapes",
        type=_parse_shape,
        action="append",
        help="override unpack shapes; repeat as N x K",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise SystemExit("iterations must be positive and warmup must be non-negative")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("a CUDA-enabled Torch runtime is required")
    native_path = Path(args.native_library) if args.native_library else None
    library = load_native_cuda_library(native_path)
    if library is None:
        raise SystemExit("standalone native library unavailable; build it or pass --native-library")
    if args.mode in ("ffi", "all"):
        _benchmark_ffi(library, device, args.iterations)
    if args.mode in ("unpack", "all"):
        if args.build_old:
            _build_old_unpack(args.verbose_build)
        old_unpack = _load_old_unpack(args.old_library)
        if old_unpack is None:
            print("old ATen extension unavailable; new path will be checked against the reference only")
        shapes = args.shapes or list(DEFAULT_SHAPES)
        _benchmark_unpack(library, old_unpack, device, shapes, args.warmup, args.iterations)


if __name__ == "__main__":
    main()
