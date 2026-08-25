import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


NODE_ROOT = Path(__file__).parents[1]
PREBUILT_MODULE_PATH = NODE_ROOT / "prebuilt.py"
BUILDER_MODULE_PATH = NODE_ROOT / "build_prebuilt_int6_unpack.py"


class TestInt6Prebuilt(unittest.TestCase):
    def _load_module(self):
        module_spec = importlib.util.spec_from_file_location(
            f"_potatoforge_int6_prebuilt_{id(self)}",
            PREBUILT_MODULE_PATH,
        )
        assert module_spec is not None
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    def _load_builder(self):
        module_spec = importlib.util.spec_from_file_location(
            f"_potatoforge_int6_builder_{id(self)}",
            BUILDER_MODULE_PATH,
        )
        assert module_spec is not None
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    def test_builder_reuses_an_empty_failed_build_directory(self) -> None:
        builder = self._load_builder()
        with tempfile.TemporaryDirectory() as directory_name:
            destination = Path(directory_name) / "existing-empty-directory"
            destination.mkdir()

            library, manifest = builder._prepare_destination(destination)

            self.assertEqual(library, destination / builder.LIBRARY_NAME)
            self.assertEqual(manifest, destination / builder.MANIFEST_NAME)
            library.touch()
            self.assertEqual(builder._prepare_destination(destination)[0], library)
            manifest.touch()
            with self.assertRaises(FileExistsError):
                builder._prepare_destination(destination)

    def test_builder_keeps_a_locked_build_directory(self) -> None:
        builder = self._load_builder()
        with tempfile.TemporaryDirectory() as directory_name:
            build_directory = Path(directory_name) / "locked-build-directory"
            build_directory.mkdir()
            with patch.object(builder.shutil, "rmtree", side_effect=PermissionError):
                builder._remove_build_directory(build_directory)

    def test_finds_an_exact_runtime_library(self) -> None:
        module = self._load_module()
        metadata = {
            "platform": "win32",
            "machine": "AMD64",
            "torch_version": "2.12.0+cu132",
            "cuda_version": "13.2",
        }
        with tempfile.TemporaryDirectory() as directory_name:
            root = Path(directory_name)
            destination = root / module._runtime_tag(metadata)
            destination.mkdir()
            library = destination / "potatoforge_int6_unpack.pyd"
            library.touch()
            (destination / "manifest.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **metadata,
                        "architectures": ["6.1", "7.5"],
                        "library": library.name,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(module, "_current_runtime_metadata", return_value=metadata),
                patch.object(module, "_current_cuda_architecture", return_value=(7, 5)),
            ):
                self.assertEqual(module.find_prebuilt_w6_unpack_library(root), library)

    def test_rejects_a_mismatched_runtime_manifest(self) -> None:
        module = self._load_module()
        metadata = {
            "platform": "win32",
            "machine": "AMD64",
            "torch_version": "2.12.0+cu132",
            "cuda_version": "13.2",
        }
        with tempfile.TemporaryDirectory() as directory_name:
            root = Path(directory_name)
            destination = root / module._runtime_tag(metadata)
            destination.mkdir()
            (destination / "manifest.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **metadata,
                        "torch_version": "different",
                        "architectures": ["7.5"],
                        "library": "potatoforge_int6_unpack.pyd",
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(module, "_current_runtime_metadata", return_value=metadata),
                patch.object(module, "_current_cuda_architecture", return_value=(7, 5)),
            ):
                self.assertIsNone(module.find_prebuilt_w6_unpack_library(root))

    def test_rejects_a_library_without_the_current_architecture(self) -> None:
        module = self._load_module()
        metadata = {
            "platform": "win32",
            "machine": "AMD64",
            "torch_version": "2.12.0+cu132",
            "cuda_version": "13.2",
        }
        with tempfile.TemporaryDirectory() as directory_name:
            root = Path(directory_name)
            destination = root / module._runtime_tag(metadata)
            destination.mkdir()
            (destination / "manifest.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        **metadata,
                        "architectures": ["7.5", "8.0+PTX"],
                        "library": "potatoforge_int6_unpack.pyd",
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(module, "_current_runtime_metadata", return_value=metadata),
                patch.object(module, "_current_cuda_architecture", return_value=(6, 1)),
            ):
                self.assertIsNone(module.find_prebuilt_w6_unpack_library(root))


if __name__ == "__main__":
    unittest.main()
