"""Torch-owned FFI wrapper for the optional standalone PotatoForge CUDA DLL."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


ABI_VERSION = 3
UINT32_MAX = (1 << 32) - 1
INT64_MAX = (1 << 63) - 1
_LOGGER = logging.getLogger(__name__)
_NATIVE_ROOT = Path(__file__).with_name("native_cuda")
_LOAD_ATTEMPTED = False
_NATIVE_LIBRARY: "NativeCudaLibrary | None" = None
_NATIVE_LOAD_ERROR: str | None = None


@dataclass(frozen=True)
class _PackedFormat:
    label: str
    values_per_group: int
    bytes_per_group: int
    native_symbol: str


_INT5_FORMAT = _PackedFormat("INT5", 8, 5, "potatoforge_unpack_int5")
_INT6_FORMAT = _PackedFormat("INT6", 4, 3, "potatoforge_unpack_int6")
_INT7_FORMAT = _PackedFormat("INT7", 8, 7, "potatoforge_unpack_int7")


class NativeCudaError(RuntimeError):
    """A native CUDA call or load failed without crossing a C++ exception."""


class NativeCudaLibrary:
    """Configured ctypes view of one ABI-versioned PotatoForge CUDA library."""

    _REQUIRED_SYMBOLS = (
        "potatoforge_cuda_abi_version",
        "potatoforge_cuda_last_error",
        "potatoforge_unpack_int5",
        "potatoforge_unpack_int6",
        "potatoforge_unpack_int7",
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
            raise NativeCudaError(f"{category}: {self.path}: {error}") from error

        if not hasattr(library, "potatoforge_cuda_abi_version"):
            raise NativeCudaError(
                "symbol/version mismatch: missing potatoforge_cuda_abi_version"
            )

        self._library = library
        self._library.potatoforge_cuda_abi_version.argtypes = []
        self._library.potatoforge_cuda_abi_version.restype = ctypes.c_uint32

        actual_version = int(self._library.potatoforge_cuda_abi_version())
        if actual_version != ABI_VERSION:
            raise NativeCudaError(
                f"ABI mismatch: expected {ABI_VERSION}, got {actual_version}"
            )

        missing = [
            symbol
            for symbol in self._REQUIRED_SYMBOLS
            if not hasattr(library, symbol)
        ]
        if missing:
            raise NativeCudaError(
                "symbol/version mismatch: missing " + ", ".join(missing)
            )

        self._library.potatoforge_cuda_last_error.argtypes = []
        self._library.potatoforge_cuda_last_error.restype = ctypes.c_char_p

        pointer = ctypes.c_void_p
        for symbol in (
            "potatoforge_unpack_int5",
            "potatoforge_unpack_int6",
            "potatoforge_unpack_int7",
        ):
            function = getattr(self._library, symbol)
            function.argtypes = [
                pointer,
                pointer,
                ctypes.c_uint32,
                pointer,
            ]
            function.restype = ctypes.c_int32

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

    def _unpack(
        self,
        format_spec: _PackedFormat,
        packed_ptr: int,
        output_ptr: int,
        total_groups: int,
        stream_ptr: int,
    ) -> None:
        status = getattr(self._library, format_spec.native_symbol)(
            self._pointer(packed_ptr),
            self._pointer(output_ptr),
            ctypes.c_uint32(total_groups),
            self._pointer(stream_ptr),
        )
        self._check_status(int(status))

    def unpack_int5(
        self,
        packed_ptr: int,
        output_ptr: int,
        total_groups: int,
        stream_ptr: int,
    ) -> None:
        self._unpack(_INT5_FORMAT, packed_ptr, output_ptr, total_groups, stream_ptr)

    def unpack_int6(
        self,
        packed_ptr: int,
        output_ptr: int,
        total_groups: int,
        stream_ptr: int,
    ) -> None:
        self._unpack(_INT6_FORMAT, packed_ptr, output_ptr, total_groups, stream_ptr)

    def unpack_int7(
        self,
        packed_ptr: int,
        output_ptr: int,
        total_groups: int,
        stream_ptr: int,
    ) -> None:
        self._unpack(_INT7_FORMAT, packed_ptr, output_ptr, total_groups, stream_ptr)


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
                "PotatoForge packed rowwise backend: native CUDA (ABI %d; DLL %s)",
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


def _validate_packed(
    packed: torch.Tensor,
    format_spec: _PackedFormat = _INT6_FORMAT,
) -> tuple[int, int, int]:
    if packed.device.type != "cuda":
        raise ValueError(f"packed {format_spec.label} input must be a CUDA tensor")
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed {format_spec.label} input must use torch.uint8")
    if packed.ndim != 2:
        raise ValueError(f"packed {format_spec.label} input must be rank 2")
    if not packed.is_contiguous():
        raise ValueError(f"packed {format_spec.label} input must be contiguous")

    out_features, packed_width = (int(dimension) for dimension in packed.shape)
    if out_features <= 0:
        raise ValueError(f"packed {format_spec.label} input must have rows")
    if packed_width <= 0:
        raise ValueError(f"packed {format_spec.label} width must be positive")
    if packed_width % format_spec.bytes_per_group != 0:
        raise ValueError(
            f"packed {format_spec.label} width must be divisible by "
            f"{format_spec.bytes_per_group}"
        )

    groups_per_row = packed_width // format_spec.bytes_per_group
    total_groups = out_features * groups_per_row
    in_features = groups_per_row * format_spec.values_per_group
    if (
        out_features > UINT32_MAX
        or groups_per_row > UINT32_MAX
        or total_groups > UINT32_MAX
        or in_features > INT64_MAX
        or out_features * in_features > INT64_MAX
    ):
        raise ValueError(f"packed {format_spec.label} tensor dimensions exceed native limits")
    return out_features, in_features, total_groups


def _unpack_packed(
    packed: torch.Tensor,
    library: NativeCudaLibrary | None,
    format_spec: _PackedFormat,
) -> torch.Tensor:
    out_features, in_features, total_groups = _validate_packed(packed, format_spec)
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
        if format_spec is _INT5_FORMAT:
            library.unpack_int5(
                packed.data_ptr(),
                output.data_ptr(),
                total_groups,
                stream_ptr,
            )
        elif format_spec is _INT6_FORMAT:
            library.unpack_int6(
                packed.data_ptr(),
                output.data_ptr(),
                total_groups,
                stream_ptr,
            )
        elif format_spec is _INT7_FORMAT:
            library.unpack_int7(
                packed.data_ptr(),
                output.data_ptr(),
                total_groups,
                stream_ptr,
            )
        else:
            raise AssertionError(f"unsupported packed format: {format_spec.label}")
    return output


def unpack_int5(
    packed: torch.Tensor,
    library: NativeCudaLibrary | None = None,
) -> torch.Tensor:
    """Decode packed [N, 5K/8] uint8 storage into signed int8 [N, K]."""

    return _unpack_packed(packed, library, _INT5_FORMAT)


def unpack_int6(
    packed: torch.Tensor,
    library: NativeCudaLibrary | None = None,
) -> torch.Tensor:
    """Decode packed [N, 3K/4] uint8 storage into signed int8 [N, K]."""

    return _unpack_packed(packed, library, _INT6_FORMAT)


def unpack_int7(
    packed: torch.Tensor,
    library: NativeCudaLibrary | None = None,
) -> torch.Tensor:
    """Decode packed [N, 7K/8] uint8 storage into signed int8 [N, K]."""

    return _unpack_packed(packed, library, _INT7_FORMAT)
