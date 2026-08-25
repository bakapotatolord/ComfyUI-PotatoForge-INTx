"""Benchmark a CUDA-only unpack of packed row-major INT6 weights."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

CUDA_SOURCES = [
    str(Path(__file__).resolve().parent / "int6_unpack.cpp"),
    str(Path(__file__).resolve().parent / "int6_unpack.cu"),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark a CUDA unpack kernel for packed row-major INT6."
    )
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--verbose-build",
        action="store_true",
        help="show the C++/CUDA extension build command",
    )
    return parser.parse_args()


def _build_extension(verbose: bool) -> None:
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    load(
        name="potatoforge_int6_unpack_sm75_files",
        sources=CUDA_SOURCES,
        extra_cflags=["/Zc:preprocessor"],
        extra_cuda_cflags=[
            "-O3",
            "-Xcompiler",
            "/Zc:preprocessor",
        ],
        with_cuda=True,
        is_python_module=False,
        verbose=verbose,
    )


def _benchmark(
    operation: Callable[[], torch.Tensor],
    warmup: int,
    iterations: int,
) -> float:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _make_packed(
    out_features: int,
    in_features: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.randint(
        0,
        256,
        (out_features, in_features // 4 * 3),
        dtype=torch.uint8,
        device=device,
    ).contiguous()


def _unpack_reference(packed: torch.Tensor) -> torch.Tensor:
    out_features = packed.shape[0]
    group_count = packed.shape[1] // 3
    packed_bytes = packed.to(torch.int32).reshape(out_features, group_count, 3)
    packed_word = (
        packed_bytes[:, :, 0]
        | (packed_bytes[:, :, 1] << 8)
        | (packed_bytes[:, :, 2] << 16)
    )
    unsigned_codes = torch.stack(
        (
            packed_word & 0x3F,
            (packed_word >> 6) & 0x3F,
            (packed_word >> 12) & 0x3F,
            (packed_word >> 18) & 0x3F,
        ),
        dim=-1,
    ).reshape(out_features, group_count * 4)
    return torch.where(
        unsigned_codes < 32,
        unsigned_codes,
        unsigned_codes - 64,
    ).to(torch.int8)


def main() -> None:
    args = _parse_args()
    if args.out_features <= 0 or args.in_features <= 0:
        raise SystemExit("feature counts must be positive.")
    if args.in_features % 4 != 0:
        raise SystemExit("--in-features must be divisible by 4.")
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("--warmup must be non-negative and --iterations positive.")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("This first CUDA exercise requires a CUDA device.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this Python environment.")

    capability = torch.cuda.get_device_capability(device)
    if capability != (7, 5):
        print(f"warning: expected SM75, found capability {capability}")

    torch.manual_seed(1234)
    packed = _make_packed(args.out_features, args.in_features, device)
    reference = _unpack_reference(packed)

    _build_extension(args.verbose_build)
    cuda_op = torch.ops.potatoforge_int6.unpack
    decoded = cuda_op(packed)
    if not torch.equal(decoded, reference):
        mismatch = (decoded != reference).nonzero()
        first = mismatch[0].tolist() if mismatch.numel() else []
        raise RuntimeError(f"CUDA unpack mismatch at {first}.")
    print("correctness: exact match with the Python unpack reference")

    def cuda_unpack() -> torch.Tensor:
        return cuda_op(packed)

    def python_unpack() -> torch.Tensor:
        return _unpack_reference(packed)

    cuda_ms = _benchmark(cuda_unpack, args.warmup, args.iterations)
    python_ms = _benchmark(python_unpack, args.warmup, args.iterations)
    packed_bytes = packed.numel()
    output_bytes = decoded.numel()
    total_bytes = packed_bytes + output_bytes
    bandwidth_gb_s = total_bytes / (cuda_ms / 1000) / 1_000_000_000

    print(f"device: {device}")
    print(f"capability: {capability[0]}.{capability[1]}")
    print(
        "shape: "
        f"packed=[{args.out_features}, {args.in_features // 4 * 3}], "
        f"decoded=[{args.out_features}, {args.in_features}]"
    )
    print(f"packed bytes read: {packed_bytes:,}")
    print(f"INT8 bytes written: {output_bytes:,}")
    print(f"CUDA unpack: {cuda_ms:.3f} ms")
    print(f"Python/Torch unpack: {python_ms:.3f} ms")
    print(f"CUDA speedup: {python_ms / cuda_ms:.2f}x")
    print(f"effective read+write bandwidth: {bandwidth_gb_s:.2f} GB/s")


if __name__ == "__main__":
    main()
