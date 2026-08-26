"""Select and load packaged CUDA unpack libraries without JIT compilation."""

from __future__ import annotations

import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any

import torch


_LOGGER = logging.getLogger(__name__)
_MANIFEST_NAME = "manifest.json"
_MANIFEST_VERSION = 1


def _current_runtime_metadata() -> dict[str, str] | None:
    cuda_version = torch.version.cuda
    machine = platform.machine().upper()
    if sys.platform != "win32" or machine != "AMD64" or cuda_version is None:
        return None
    return {
        "platform": sys.platform,
        "machine": machine,
        "torch_version": torch.__version__,
        "cuda_version": cuda_version,
    }


def _runtime_tag(metadata: dict[str, str]) -> str:
    return "--".join(
        (
            f"{metadata['platform']}-{metadata['machine'].lower()}",
            f"torch-{metadata['torch_version']}",
            f"cuda-{metadata['cuda_version']}",
        )
    )


def _current_cuda_architecture(device: torch.device | None) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability(device)


def _supports_cuda_architecture(
    architectures: object,
    current_architecture: tuple[int, int] | None,
) -> bool:
    if (
        current_architecture is None
        or not isinstance(architectures, list)
        or not all(isinstance(architecture, str) for architecture in architectures)
    ):
        return False
    current = f"{current_architecture[0]}.{current_architecture[1]}"
    if current in architectures:
        return True
    for architecture in architectures:
        if not architecture.endswith("+PTX"):
            continue
        try:
            ptx_architecture = tuple(
                map(int, architecture.removesuffix("+PTX").split("."))
            )
        except ValueError:
            continue
        if len(ptx_architecture) == 2 and ptx_architecture <= current_architecture:
            return True
    return False


def find_prebuilt_w6_unpack_library(
    prebuilt_root: Path | None = None,
    device: torch.device | None = None,
) -> Path | None:
    """Return the exact-runtime packaged library, if one is present."""

    metadata = _current_runtime_metadata()
    if metadata is None:
        return None
    root = prebuilt_root or Path(__file__).with_name("prebuilt")
    manifest_path = root / _runtime_tag(metadata) / _MANIFEST_NAME
    try:
        with manifest_path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None

    if not isinstance(manifest, dict) or manifest.get("format_version") != _MANIFEST_VERSION:
        _LOGGER.warning("Ignoring invalid W6 CUDA prebuilt manifest: %s", manifest_path)
        return None
    if any(manifest.get(key) != value for key, value in metadata.items()):
        _LOGGER.warning("Ignoring incompatible W6 CUDA prebuilt manifest: %s", manifest_path)
        return None
    if not _supports_cuda_architecture(
        manifest.get("architectures"),
        _current_cuda_architecture(device),
    ):
        _LOGGER.warning("Ignoring unsupported W6 CUDA prebuilt: %s", manifest_path)
        return None
    library_name = manifest.get("library")
    if (
        not isinstance(library_name, str)
        or Path(library_name).name != library_name
        or not library_name.endswith(".pyd")
    ):
        _LOGGER.warning("Ignoring invalid W6 CUDA library name: %s", manifest_path)
        return None
    library_path = manifest_path.parent / library_name
    return library_path if library_path.is_file() else None


def load_prebuilt_w6_unpack_op(device: torch.device) -> Any | None:
    """Load the packaged unpack operator for this exact Torch runtime."""

    library_path = find_prebuilt_w6_unpack_library(device=device)
    if library_path is None:
        return None
    try:
        torch.ops.load_library(str(library_path))
        _LOGGER.info("PotatoForge INT6 backend: ATen extension (%s)", library_path)
        return torch.ops.potatoforge_int6.unpack
    except Exception:
        _LOGGER.exception("Could not load W6 CUDA prebuilt: %s", library_path)
        return None
