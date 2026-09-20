"""Build the standalone PotatoForge CUDA library without Torch or Python headers."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


ABI_VERSION = 3
NATIVE_EXPORTS = [
    "potatoforge_unpack_int5",
    "potatoforge_unpack_int6",
    "potatoforge_unpack_int7",
]
DEFAULT_ARCHITECTURES = "7.5;8.0;8.6;8.9;9.0;10.0;12.0"
DEFAULT_PTX_ARCHITECTURE = "10.0"
SOURCE = Path(__file__).with_name("native_cuda") / "potatoforge_cuda.cu"
DEFAULT_OUTPUT = (
    Path(__file__).with_name("native_cuda")
    / "build"
    / ("potatoforge_cuda.dll" if os.name == "nt" else "libpotatoforge_cuda.so")
)


def _parse_architectures(value: str) -> list[str]:
    architectures = [item.strip() for item in re.split(r"[,;]", value) if item.strip()]
    if not architectures or any(not re.fullmatch(r"\d+\.\d+", item) for item in architectures):
        raise ValueError("architectures must be a non-empty list such as 7.5;8.0;9.0")
    return architectures


def _architecture_flags(architectures: list[str], include_ptx: bool) -> list[str]:
    flags: list[str] = []
    for architecture in architectures:
        digits = architecture.replace(".", "")
        flags.append(f"-gencode=arch=compute_{digits},code=sm_{digits}")
    if include_ptx:
        digits = DEFAULT_PTX_ARCHITECTURE.replace(".", "")
        flags.append(f"-gencode=arch=compute_{digits},code=compute_{digits}")
    return flags


def _find_nvcc(explicit: str | None) -> str:
    if explicit:
        return explicit
    for environment_name in ("CUDA_HOME", "CUDA_PATH"):
        cuda_home = os.environ.get(environment_name)
        if cuda_home:
            candidate = Path(cuda_home) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            if candidate.is_file():
                return str(candidate)
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    raise FileNotFoundError("nvcc was not found; pass --nvcc or set CUDA_HOME/CUDA_PATH")


def _build_command(
    nvcc: str,
    output: Path,
    architectures: list[str],
    include_ptx: bool,
) -> list[str]:
    command = [
        nvcc,
        "--shared",
        "-O3",
        "-std=c++17",
        "-cudart=static",
        *(_architecture_flags(architectures, include_ptx)),
    ]
    if os.name == "nt":
        command.extend(["-Xcompiler=/EHsc", "-Xcompiler=/MT"])
    else:
        command.append("-Xcompiler=-fPIC")
    command.extend(["-o", str(output), str(SOURCE)])
    return command


def _toolkit_version(nvcc: str) -> str:
    result = subprocess.run(
        [nvcc, "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip().splitlines()[-1]


def _format_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


def _parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", help="explicit nvcc executable")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--architectures",
        default=DEFAULT_ARCHITECTURES,
        help="semicolon/comma-separated real SM targets; CUDA 12.8 baseline by default",
    )
    parser.add_argument(
        "--ptx",
        action="store_true",
        help="also embed one base compute_100 PTX fallback",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the reproducible command without compiling",
    )
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> None:
    parsed = _parse_arguments(arguments)
    architectures = _parse_architectures(parsed.architectures)
    nvcc = _find_nvcc(parsed.nvcc)
    command = _build_command(nvcc, parsed.output, architectures, parsed.ptx)
    print(_format_command(command))
    if parsed.dry_run:
        return
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing native CUDA source: {SOURCE}")
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    manifest = {
        "abi_version": ABI_VERSION,
        "architectures": architectures,
        "cuda_toolkit": _toolkit_version(nvcc),
        "exports": NATIVE_EXPORTS,
        "library": parsed.output.name,
        "ptx_architecture": "compute_100" if parsed.ptx else None,
        "runtime_linkage": (
            "static CUDA runtime, static MSVC CRT on Windows"
            if os.name == "nt"
            else "static CUDA runtime"
        ),
    }
    manifest_path = parsed.output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"built: {parsed.output} ({parsed.output.stat().st_size:,} bytes)")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
