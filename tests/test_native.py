import importlib.util
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import torch


NODE_ROOT = Path(__file__).parents[1]
NATIVE_MODULE_PATH = NODE_ROOT / "native.py"


def _load_native_module():
    module_spec = importlib.util.spec_from_file_location(
        f"_potatoforge_int6_native_{id(object())}",
        NATIVE_MODULE_PATH,
    )
    assert module_spec is not None
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


class FakeTensor:
    def __init__(
        self,
        *,
        shape=(1, 3),
        dtype=torch.uint8,
        device="cuda",
        contiguous=True,
        pointer=101,
    ):
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device(device)
        self.ndim = len(shape)
        self._contiguous = contiguous
        self._pointer = pointer

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._pointer

    def numel(self):
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result


class FakeNativeLibrary:
    def __init__(self):
        self.calls = []

    def unpack_int6(self, packed_ptr, output_ptr, total_groups, stream_ptr):
        self.calls.append((packed_ptr, output_ptr, total_groups, stream_ptr))

    def unpack_int5(self, packed_ptr, output_ptr, total_groups, stream_ptr):
        self.calls.append(("int5", packed_ptr, output_ptr, total_groups, stream_ptr))

    def unpack_int7(self, packed_ptr, output_ptr, total_groups, stream_ptr):
        self.calls.append(("int7", packed_ptr, output_ptr, total_groups, stream_ptr))


class TestNativeWrapper(unittest.TestCase):
    def setUp(self):
        self.native = _load_native_module()

    def test_validates_shape_dtype_device_and_layout(self):
        library = FakeNativeLibrary()
        cases = (
            (FakeTensor(device="cpu"), "CUDA tensor"),
            (FakeTensor(dtype=torch.int8), "torch.uint8"),
            (FakeTensor(shape=(1, 3, 1)), "rank 2"),
            (FakeTensor(contiguous=False), "contiguous"),
            (FakeTensor(shape=(1, 0)), "positive"),
            (FakeTensor(shape=(1, 4)), "divisible by 3"),
            (FakeTensor(shape=(self.native.UINT32_MAX, 6)), "native limits"),
        )
        for tensor, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.native.unpack_int6(tensor, library)
        self.assertEqual(library.calls, [])

    def test_passes_torch_pointers_and_current_stream_to_native(self):
        packed = FakeTensor(shape=(2, 6), pointer=111)
        output = FakeTensor(shape=(2, 8), dtype=torch.int8, pointer=222)
        library = FakeNativeLibrary()
        with (
            patch.object(self.native.torch, "empty", return_value=output),
            patch.object(
                self.native.torch.cuda,
                "current_stream",
                return_value=types.SimpleNamespace(
                    __cuda_stream__=lambda: (0, 777),
                    cuda_stream=666,
                ),
            ),
            patch.object(
                self.native.torch.cuda,
                "device",
                return_value=nullcontext(),
            ),
        ):
            self.assertIs(self.native.unpack_int6(packed, library), output)
        self.assertEqual(library.calls, [(111, 222, 4, 777)])

    def test_int5_uses_five_byte_groups_and_eight_output_values(self):
        packed = FakeTensor(shape=(2, 5), pointer=311)
        output = FakeTensor(shape=(2, 8), dtype=torch.int8, pointer=322)
        library = FakeNativeLibrary()
        with (
            patch.object(self.native.torch, "empty", return_value=output),
            patch.object(
                self.native.torch.cuda,
                "current_stream",
                return_value=types.SimpleNamespace(cuda_stream=888),
            ),
            patch.object(
                self.native.torch.cuda,
                "device",
                return_value=nullcontext(),
            ),
        ):
            self.assertIs(self.native.unpack_int5(packed, library), output)
        self.assertEqual(library.calls, [("int5", 311, 322, 2, 888)])

    def test_int5_validates_packed_width_and_native_limits(self):
        library = FakeNativeLibrary()
        cases = (
            (FakeTensor(shape=(1, 3)), "divisible by 5"),
            (FakeTensor(shape=(self.native.UINT32_MAX, 10)), "native limits"),
        )
        for tensor, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.native.unpack_int5(tensor, library)
        self.assertEqual(library.calls, [])

    def test_int7_uses_seven_byte_groups_and_eight_output_values(self):
        packed = FakeTensor(shape=(2, 14), pointer=411)
        output = FakeTensor(shape=(2, 16), dtype=torch.int8, pointer=422)
        library = FakeNativeLibrary()
        with (
            patch.object(self.native.torch, "empty", return_value=output),
            patch.object(
                self.native.torch.cuda,
                "current_stream",
                return_value=types.SimpleNamespace(cuda_stream=999),
            ),
            patch.object(
                self.native.torch.cuda,
                "device",
                return_value=nullcontext(),
            ),
        ):
            self.assertIs(self.native.unpack_int7(packed, library), output)
        self.assertEqual(library.calls, [("int7", 411, 422, 4, 999)])

    def test_int7_validates_packed_width_and_native_limits(self):
        library = FakeNativeLibrary()
        cases = (
            (FakeTensor(device="cpu", shape=(1, 7)), "CUDA tensor"),
            (FakeTensor(dtype=torch.int8, shape=(1, 7)), "torch.uint8"),
            (FakeTensor(shape=(1, 7, 1)), "rank 2"),
            (FakeTensor(shape=(1, 14), contiguous=False), "contiguous"),
            (FakeTensor(shape=(0, 7)), "rows"),
            (FakeTensor(shape=(1, 0)), "positive"),
            (FakeTensor(shape=(1, 8)), "divisible by 7"),
            (FakeTensor(shape=(self.native.UINT32_MAX, 14)), "native limits"),
        )
        for tensor, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.native.unpack_int7(tensor, library)
        self.assertEqual(library.calls, [])

    def test_no_record_stream_or_synchronization_is_added(self):
        packed = FakeTensor()
        output = FakeTensor(dtype=torch.int8, pointer=202)
        library = FakeNativeLibrary()
        with (
            patch.object(self.native.torch, "empty", return_value=output),
            patch.object(
                self.native.torch.cuda,
                "current_stream",
                return_value=types.SimpleNamespace(cuda_stream=778),
            ),
            patch.object(
                self.native.torch.cuda,
                "device",
                return_value=nullcontext(),
            ),
            patch.object(output, "record_stream", create=True) as record_stream,
            patch.object(self.native.torch.cuda, "synchronize") as synchronize,
        ):
            self.native.unpack_int6(packed, library)
            self.native.unpack_int7(FakeTensor(shape=(1, 7)), library)
        record_stream.assert_not_called()
        synchronize.assert_not_called()


class FakeCtypesFunction:
    def __init__(self, result):
        self.result = result
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.result


class TestNativeAbi(unittest.TestCase):
    def setUp(self):
        self.native = _load_native_module()

    def _fake_library(self, version=3):
        return types.SimpleNamespace(
            potatoforge_cuda_abi_version=FakeCtypesFunction(version),
            potatoforge_cuda_last_error=FakeCtypesFunction(b"success"),
            potatoforge_unpack_int5=FakeCtypesFunction(0),
            potatoforge_unpack_int6=FakeCtypesFunction(0),
            potatoforge_unpack_int7=FakeCtypesFunction(0),
        )

    def test_checks_abi_version_and_configures_unpack_symbol(self):
        fake_library = self._fake_library()
        with patch.object(self.native.ctypes, "CDLL", return_value=fake_library):
            library = self.native.NativeCudaLibrary("potatoforge_cuda.dll")
        library.unpack_int6(0, 0, 0, 0)
        library.unpack_int5(0, 0, 0, 0)
        library.unpack_int7(0, 0, 0, 0)
        self.assertEqual(
            fake_library.potatoforge_unpack_int6.argtypes[-1],
            self.native.ctypes.c_void_p,
        )
        self.assertEqual(
            fake_library.potatoforge_unpack_int5.argtypes[-1],
            self.native.ctypes.c_void_p,
        )
        self.assertEqual(
            fake_library.potatoforge_unpack_int7.argtypes[-1],
            self.native.ctypes.c_void_p,
        )

    def test_rejects_missing_w7_symbol(self):
        fake_library = self._fake_library()
        del fake_library.potatoforge_unpack_int7
        with patch.object(self.native.ctypes, "CDLL", return_value=fake_library):
            with self.assertRaisesRegex(
                self.native.NativeCudaError,
                "missing potatoforge_unpack_int7",
            ):
                self.native.NativeCudaLibrary("potatoforge_cuda.dll")

    def test_rejects_abi_version_mismatch(self):
        with patch.object(
            self.native.ctypes,
            "CDLL",
            return_value=self._fake_library(version=2),
        ):
            with self.assertRaisesRegex(self.native.NativeCudaError, "ABI mismatch"):
                self.native.NativeCudaLibrary("potatoforge_cuda.dll")

    def test_abi_two_library_reports_abi_mismatch_before_w7_symbol(self):
        fake_library = self._fake_library(version=2)
        del fake_library.potatoforge_unpack_int7
        with patch.object(self.native.ctypes, "CDLL", return_value=fake_library):
            with self.assertRaisesRegex(
                self.native.NativeCudaError,
                r"ABI mismatch: expected 3, got 2",
            ):
                self.native.NativeCudaLibrary("potatoforge_cuda.dll")

    def test_optional_loader_reports_missing_dll(self):
        with patch.object(
            self.native,
            "_candidate_paths",
            return_value=[Path("missing-potatoforge-cuda.dll")],
        ):
            self.assertIsNone(self.native.load_native_cuda_library())
        self.assertIn("DLL not found", self.native.native_cuda_load_error() or "")

    def test_optional_loader_converts_native_load_failures_to_fallback(self):
        failures = (
            "symbol/version mismatch: missing potatoforge_cuda_abi_version",
            "native initialization failure: driver unavailable",
        )
        for message in failures:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as directory:
                    candidate = Path(directory) / "potatoforge_cuda.dll"
                    candidate.touch()
                    self.native._LOAD_ATTEMPTED = False
                    self.native._NATIVE_LIBRARY = None
                    self.native._NATIVE_LOAD_ERROR = None
                    with (
                        patch.object(
                            self.native,
                            "_candidate_paths",
                            return_value=[candidate],
                        ),
                        patch.object(
                            self.native,
                            "NativeCudaLibrary",
                            side_effect=self.native.NativeCudaError(message),
                        ),
                    ):
                        self.assertIsNone(self.native.load_native_cuda_library())
                    self.assertIn(message, self.native.native_cuda_load_error() or "")


if __name__ == "__main__":
    unittest.main()
