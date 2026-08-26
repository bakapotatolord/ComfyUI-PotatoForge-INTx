"""Torch-owned FFI wrapper for the optional standalone PotatoForge CUDA DLL."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

import torch


ABI_VERSION = 1
UINT32_MAX = (1 << 32) - 1
INT64_MAX = (1 << 63) - 1
_LOGGER = logging.getLogger(__name__)
_NATIVE_ROOT = Path(__file__).with_name("native_cuda")
_LOAD_ATTEMPTED = False
_NATIVE_LIBRARY: "NativeCudaLibrary | None" = None
_NATIVE_LOAD_ERROR: str | None = None


class NativeCudaError(RuntimeError):
    """A native CUDA call or load failed without crossing a C++ exception."""


class NativeCudaLibrary:
    """Configured ctypes view of one ABI-versioned PotatoForge CUDA library."""

    _REQUIRED_SYMBOLS = (
        "potatoforge_cuda_abi_version",
        "potatoforge_cuda_last_error",
        "potatoforge_noop",
        "potatoforge_unpack_int6",
    )

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).resolve()
        try:
            library = ctypes.CDLL(str(self.path))
        except OSError as error:
            detail = str(error)
            lowered = detail.lower()
            if "126" in lowered or "could not be found" in lowered:
                category = "DLL not found or dependency missing"
            elif "193" in lowered:
                category = "architecture mismatch"
            elif "1114" in lowered:
                category = "native initialization failure"
            else:
                category = "native initialization failure"
            raise NativeCudaError(
                f"{category}: {self.path}: {error}"
            ) from error

        missing = [
            symbol
            for symbol in self._REQUIRED_SYMBOLS
            if not hasattr(library, symbol)
        ]
        if missing:
            raise NativeCudaError(
                "symbol/version mismatch: missing " + ", ".join(missing)
            )

        self._library = library
        self._library.potatoforge_cuda_abi_version.argtypes = []
        self._library.potatoforge_cuda_abi_version.restype = ctypes.c_uint32
        self._library.potatoforge_cuda_last_error.argtypes = []
        self._library.potatoforge_cuda_last_error.restype = ctypes.c_char_p

        pointer = ctypes.c_void_p
        self._library.potatoforge_noop.argtypes = [
            pointer,
            pointer,
            ctypes.c_uint32,
            pointer,
        ]
        self._library.potatoforge_noop.restype = ctypes.c_int32
        self._library.potatoforge_unpack_int6.argtypes = [
            pointer,
            pointer,
            ctypes.c_uint32,
            pointer,
        ]
        self._library.potatoforge_unpack_int6.restype = ctypes.c_int32

        actual_version = int(self._library.potatoforge_cuda_abi_version())
        if actual_version != ABI_VERSION:
            raise NativeCudaError(
                f"ABI mismatch: expected {ABI_VERSION}, got {actual_version}"
            )

    @staticmethod
    def _pointer(value: int | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(None if value in (None, 0) else int(value))

    def _last_error(self) -> str:
        message = self._library.potatoforge_cuda_last_error()
        if not message:
            return "unknown native CUDA error"
        return message.decode("utf-8", errors="replace")

    def _check_status(self, status: int) -> None:
        if status == 0:
            return
        detail = self._last_error()
        if "insufficient" in detail.lower() and "driver" in detail.lower():
            category = "driver too old"
        elif "no kernel image" in detail.lower() or "invalid device function" in detail.lower():
            category = "unsupported GPU"
        else:
            category = "native CUDA launch failure"
        raise NativeCudaError(f"{category}: {detail} (status {status})")

    def noop(
        self,
        input_ptr: int | None,
        output_ptr: int | None,
        n: int,
        stream_ptr: int | None,
    ) -> None:
        status = self._library.potatoforge_noop(
            self._pointer(input_ptr),
            self._pointer(output_ptr),
            ctypes.c_uint32(n),
            self._pointer(stream_ptr),
        )
        self._check_status(int(status))

    def noop_tensors(self, input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> None:
        with torch.cuda.device(input_tensor.device):
            stream = torch.cuda.current_stream(input_tensor.device)
            self.noop(
                input_tensor.data_ptr(),
                output_tensor.data_ptr(),
                input_tensor.numel(),
                _stream_pointer(stream),
            )

    def unpack_int6(
        self,
        packed_ptr: int,
        output_ptr: int,
        total_groups: int,
        stream_ptr: int,
    ) -> None:
        status = self._library.potatoforge_unpack_int6(
            self._pointer(packed_ptr),
            self._pointer(output_ptr),
            ctypes.c_uint32(total_groups),
            self._pointer(stream_ptr),
        )
        self._check_status(int(status))


def _stream_pointer(stream: Any) -> int:
    stream_protocol = getattr(stream, "__cuda_stream__", None)
    if callable(stream_protocol):
        version, pointer = stream_protocol()
        if version != 0:
            raise NativeCudaError(
                f"unsupported CUDA stream protocol version: {version}"
            )
        return int(pointer)
    pointer = getattr(stream, "cuda_stream", None)
    if pointer is None:
        raise NativeCudaError(
            "PyTorch CUDA Stream does not expose its cuda_stream pointer"
        )
    return int(pointer)


def _library_name() -> str:
    if sys.platform == "win32":
        return "potatoforge_cuda.dll"
    if sys.platform.startswith("linux"):
        return "libpotatoforge_cuda.so"
    raise NativeCudaError(f"unsupported platform: {platform.system()}")


def _candidate_paths() -> list[Path]:
    library_name = _library_name()
    configured = os.environ.get("POTATOFORGE_CUDA_LIBRARY")
    if configured:
        return [Path(configured)]
    return [
        _NATIVE_ROOT / library_name,
        _NATIVE_ROOT / "build" / library_name,
    ]


def native_cuda_load_error() -> str | None:
    """Return the last optional-backend failure for diagnostics."""

    return _NATIVE_LOAD_ERROR


def load_native_cuda_library(
    path: Path | str | None = None,
) -> NativeCudaLibrary | None:
    """Load the optional library once; return None so callers can use fallback."""

    global _LOAD_ATTEMPTED, _NATIVE_LIBRARY, _NATIVE_LOAD_ERROR

    if path is not None:
        return NativeCudaLibrary(path)
    if _LOAD_ATTEMPTED:
        return _NATIVE_LIBRARY

    _LOAD_ATTEMPTED = True
    candidates = _candidate_paths()
    failures: list[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            _NATIVE_LIBRARY = NativeCudaLibrary(candidate)
            _LOGGER.info(
                "PotatoForge INT6 backend: native CUDA (ABI %d; DLL %s)",
                ABI_VERSION,
                candidate,
            )
            return _NATIVE_LIBRARY
        except NativeCudaError as error:
            failures.append(str(error))

    if failures:
        _NATIVE_LOAD_ERROR = failures[-1]
    else:
        searched = ", ".join(str(candidate) for candidate in candidates)
        _NATIVE_LOAD_ERROR = f"DLL not found: searched {searched}"
    _LOGGER.info(
        "PotatoForge CUDA backend unavailable: using fallback (%s)",
        _NATIVE_LOAD_ERROR,
    )
    return None


def _validate_packed(packed: torch.Tensor) -> tuple[int, int, int]:
    if packed.device.type != "cuda":
        raise ValueError("packed INT6 input must be a CUDA tensor")
    if packed.dtype != torch.uint8:
        raise ValueError("packed INT6 input must use torch.uint8")
    if packed.ndim != 2:
        raise ValueError("packed INT6 input must be rank 2")
    if not packed.is_contiguous():
        raise ValueError("packed INT6 input must be contiguous")

    out_features, packed_width = (int(dimension) for dimension in packed.shape)
    if out_features <= 0:
        raise ValueError("packed INT6 input must have rows")
    if packed_width <= 0:
        raise ValueError("packed INT6 width must be positive")
    if packed_width % 3 != 0:
        raise ValueError("packed INT6 width must be divisible by 3")

    groups_per_row = packed_width // 3
    total_groups = out_features * groups_per_row
    in_features = groups_per_row * 4
    if (
        out_features > UINT32_MAX
        or groups_per_row > UINT32_MAX
        or total_groups > UINT32_MAX
        or in_features > INT64_MAX
        or out_features * in_features > INT64_MAX
    ):
        raise ValueError("packed INT6 tensor dimensions exceed native limits")
    return out_features, in_features, total_groups


def unpack_int6(
    packed: torch.Tensor,
    library: NativeCudaLibrary | None = None,
) -> torch.Tensor:
    """Decode packed [N, 3K/4] uint8 storage into signed int8 [N, K]."""

    out_features, in_features, total_groups = _validate_packed(packed)
    library = library or load_native_cuda_library()
    if library is None:
        detail = native_cuda_load_error() or "native CUDA library is unavailable"
        raise NativeCudaError(detail)

    output = torch.empty(
        (out_features, in_features),
        dtype=torch.int8,
        device=packed.device,
    )
    with torch.cuda.device(packed.device):
        stream_ptr = _stream_pointer(torch.cuda.current_stream(packed.device))
        library.unpack_int6(
            packed.data_ptr(),
            output.data_ptr(),
            total_groups,
            stream_ptr,
        )
    return output
