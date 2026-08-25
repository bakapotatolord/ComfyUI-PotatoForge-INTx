import importlib.util
import unittest
from pathlib import Path


NODE_ROOT = Path(__file__).parents[1]
BUILDER_PATH = NODE_ROOT / "build_native_cuda.py"


def _load_builder():
    module_spec = importlib.util.spec_from_file_location(
        f"_potatoforge_native_builder_{id(object())}",
        BUILDER_PATH,
    )
    assert module_spec is not None
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(module)
    return module


class TestNativeBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = _load_builder()

    def test_build_command_has_no_torch_or_python_inputs(self):
        command = self.builder._build_command(
            "nvcc",
            Path("out.dll"),
            ["7.5", "12.0"],
            False,
        )
        self.assertIn("-cudart=static", command)
        self.assertIn("-gencode=arch=compute_75,code=sm_75", command)
        self.assertIn("-gencode=arch=compute_120,code=sm_120", command)
        self.assertEqual(command[-1], str(self.builder.SOURCE))
        self.assertFalse(any("torch" in argument.lower() for argument in command))
        self.assertFalse(any("python" in argument.lower() for argument in command))

    def test_ptx_is_explicit_and_only_for_the_highest_target(self):
        flags = self.builder._architecture_flags(["7.5", "12.0"], True)
        self.assertEqual(
            flags[-1],
            "-gencode=arch=compute_120,code=compute_120",
        )


if __name__ == "__main__":
    unittest.main()
