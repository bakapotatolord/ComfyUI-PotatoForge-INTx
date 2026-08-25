"""Build a tagged Windows prebuilt W6 CUDA decoder with the active Torch."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.cpp_extension import load


DEFAULT_ARCHITECTURES = "7.5;8.0;8.6;8.9;9.0+PTX"
LIBRARY_NAME = "potatoforge_int6_unpack.pyd"
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
NODE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = NODE_ROOT / "prebuilt"
SOURCES = (
    NODE_ROOT / "int6_unpack.cpp",
    NODE_ROOT / "int6_unpack.cu",
)


def _runtime_metadata() -> dict[str, str]:
    if (
        os.name != "nt"
        or platform.machine().upper() != "AMD64"
        or torch.version.cuda is None
    ):
        raise RuntimeError("Build prebuilt W6 CUDA libraries only on Windows with CUDA Torch.")
    return {
        "platform": "win32",
        "machine": platform.machine().upper(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _runtime_tag(metadata: dict[str, str]) -> str:
    return "--".join(
        (
            f"{metadata['platform']}-{metadata['machine'].lower()}",
            f"torch-{metadata['torch_version']}",
            f"cuda-{metadata['cuda_version']}",
        )
    )


def _parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory containing runtime-tagged prebuilt libraries.",
    )
    parser.add_argument(
        "--architectures",
        default=DEFAULT_ARCHITECTURES,
        help="Explicit TORCH_CUDA_ARCH_LIST for the fatbinary.",
    )
    return parser.parse_args(arguments)


def _prepare_destination(destination: Path) -> tuple[Path, Path]:
    library_destination = destination / LIBRARY_NAME
    manifest_destination = destination / MANIFEST_NAME
    if manifest_destination.exists():
        raise FileExistsError(f"Prebuilt artifact already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    return library_destination, manifest_destination


def _remove_build_directory(build_directory: Path) -> None:
    try:
        shutil.rmtree(build_directory)
    except PermissionError:
        print(f"Keeping loaded build directory for Windows cleanup: {build_directory}")


def main(arguments: Sequence[str] | None = None) -> None:
    parsed = _parse_arguments(arguments)
    metadata = _runtime_metadata()
    destination = parsed.output_root / _runtime_tag(metadata)
    library_destination, manifest_destination = _prepare_destination(destination)
    if not all(source.is_file() for source in SOURCES):
        raise FileNotFoundError("Missing W6 CUDA source file.")

    os.environ["TORCH_CUDA_ARCH_LIST"] = parsed.architectures
    build_directory = Path(tempfile.mkdtemp(prefix="potatoforge-int6-unpack-"))
    try:
        built_library = Path(
            load(
                name="potatoforge_int6_unpack_prebuilt",
                sources=[str(source) for source in SOURCES],
                extra_cflags=["/Zc:preprocessor"],
                extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
                build_directory=build_directory,
                with_cuda=True,
                is_python_module=False,
                verbose=True,
            )
        )
        shutil.copy2(built_library, library_destination)
    finally:
        _remove_build_directory(build_directory)

    manifest = {
        "format_version": MANIFEST_VERSION,
        **metadata,
        "architectures": parsed.architectures.split(";"),
        "library": LIBRARY_NAME,
    }
    with manifest_destination.open("x", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")
    print(f"Built W6 CUDA prebuilt: {library_destination}")


if __name__ == "__main__":
    main()
