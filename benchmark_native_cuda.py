"""Compare native packed-rowwise unpack with the Torch/reference decoder."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import torch

from native import (
    NativeCudaLibrary,
    load_native_cuda_library,
    unpack_int5,
    unpack_int6,
    unpack_int7,
)


DEFAULT_SHAPES = (
    (11520, 3840),
    (10240, 3840),
    (3840, 10240),
    (16384, 6144),
    (6144, 16384),
    (6144, 6144),
    (1536, 6144),
)


_FORMAT_CONFIGS = {
    "int5": {
        "label": "INT5",
        "values_per_group": 8,
        "bytes_per_group": 5,
        "unpack": unpack_int5,
    },
    "int6": {
        "label": "INT6",
        "values_per_group": 4,
        "bytes_per_group": 3,
        "unpack": unpack_int6,
    },
    "int7": {
        "label": "INT7",
        "values_per_group": 8,
        "bytes_per_group": 7,
        "unpack": unpack_int7,
    },
}


def _parse_shape(value: str) -> tuple[int, int]:
    try:
        rows, columns = value.lower().split("x", 1)
        shape = (int(rows), int(columns))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape must be N x K, for example 11520x3840") from error
    if shape[0] <= 0 or shape[1] <= 0:
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    return shape


def _reference_decode(packed: torch.Tensor, format_name: str) -> torch.Tensor:
    config = _FORMAT_CONFIGS[format_name]
    rows = packed.shape[0]
    groups = packed.shape[1] // config["bytes_per_group"]
    values = packed.to(torch.int64).reshape(
        rows,
        groups,
        config["bytes_per_group"],
    )
    if format_name == "int5":
        word = (
            values[:, :, 0]
            | (values[:, :, 1] << 8)
            | (values[:, :, 2] << 16)
            | (values[:, :, 3] << 24)
            | (values[:, :, 4] << 32)
        )
        unsigned = torch.stack(
            (
                word & 0x1F,
                (word >> 5) & 0x1F,
                (word >> 10) & 0x1F,
                (word >> 15) & 0x1F,
                (word >> 20) & 0x1F,
                (word >> 25) & 0x1F,
                (word >> 30) & 0x1F,
                (word >> 35) & 0x1F,
            ),
            dim=-1,
        ).reshape(rows, groups * 8)
        return torch.where(unsigned < 16, unsigned, unsigned - 32).to(torch.int8)

    if format_name == "int7":
        word = (
            values[:, :, 0]
            | (values[:, :, 1] << 8)
            | (values[:, :, 2] << 16)
            | (values[:, :, 3] << 24)
            | (values[:, :, 4] << 32)
            | (values[:, :, 5] << 40)
            | (values[:, :, 6] << 48)
        )
        unsigned = torch.stack(
            (
                word & 0x7F,
                (word >> 7) & 0x7F,
                (word >> 14) & 0x7F,
                (word >> 21) & 0x7F,
                (word >> 28) & 0x7F,
                (word >> 35) & 0x7F,
                (word >> 42) & 0x7F,
                (word >> 49) & 0x7F,
            ),
            dim=-1,
        ).reshape(rows, groups * 8)
        return torch.where(unsigned < 64, unsigned, unsigned - 128).to(torch.int8)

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


def _benchmark_unpack(
    library: NativeCudaLibrary,
    device: torch.device,
    shapes: list[tuple[int, int]],
    warmup: int,
    iterations: int,
    format_name: str,
) -> None:
    config = _FORMAT_CONFIGS[format_name]
    print(f"\n{config['label']} unpack benchmark")
    print("shape                 native device   native host   exact")
    for rows, columns in shapes:
        if columns % config["values_per_group"]:
            raise SystemExit(
                f"{config['label']} benchmark K must be divisible by "
                f"{config['values_per_group']}: {rows}x{columns}"
            )
        packed = torch.randint(
            0,
            256,
            (rows, columns // config["values_per_group"] * config["bytes_per_group"]),
            dtype=torch.uint8,
            device=device,
        ).contiguous()
        reference = _reference_decode(packed, format_name)
        native_operation = lambda: config["unpack"](packed, library)
        native_result = native_operation()
        torch.cuda.synchronize(device)
        exact = torch.equal(native_result, reference)
        native_device = _measure_device(native_operation, warmup, iterations)
        native_host = _measure_host(native_operation, warmup, iterations)
        print(
            f"{rows:>5}x{columns:<10} {native_device:>13.3f} ms"
            f" {native_host:>11.3f} ms {'yes' if exact else 'NO'}"
        )
        del packed, reference, native_result
        torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--format", choices=tuple(_FORMAT_CONFIGS), default="int6")
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=10)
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
    shapes = args.shapes or list(DEFAULT_SHAPES)
    _benchmark_unpack(
        library,
        device,
        shapes,
        args.warmup,
        args.iterations,
        args.format,
    )


if __name__ == "__main__":
    main()
