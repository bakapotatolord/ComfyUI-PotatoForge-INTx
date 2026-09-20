import importlib.util
import json
import os
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

import torch


NODE_DIRECTORY = Path(__file__).parents[1]


def _apply_hadamard_reference(
    weights: torch.Tensor,
    group_size: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    base = torch.tensor(
        (
            (1.0, 1.0, 1.0, -1.0),
            (1.0, 1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0, 1.0),
        ),
        device=weights.device,
        dtype=torch.float32,
    )
    hadamard = base
    while hadamard.shape[0] < group_size:
        hadamard = torch.kron(hadamard, base)
    hadamard = hadamard / group_size**0.5
    return (weights.float().reshape(-1, group_size) @ hadamard.T).reshape(
        weights.shape
    ).to(output_dtype)


def _pack_w5(codes: list[int]) -> list[int]:
    if len(codes) % 8:
        raise ValueError("code count must be a multiple of eight")
    packed = bytearray()
    for offset in range(0, len(codes), 8):
        word = 0
        for index, code in enumerate(codes[offset : offset + 8]):
            if not -16 <= code <= 15:
                raise ValueError("INT5 code out of range")
            word |= (code & 0x1F) << (5 * index)
        packed.extend(
            (
                word & 0xFF,
                (word >> 8) & 0xFF,
                (word >> 16) & 0xFF,
                (word >> 24) & 0xFF,
                (word >> 32) & 0xFF,
            )
        )
    return list(packed)


def _pack_w7(codes: list[int]) -> list[int]:
    if len(codes) % 8:
        raise ValueError("code count must be a multiple of eight")
    packed = bytearray()
    for offset in range(0, len(codes), 8):
        word = 0
        for index, code in enumerate(codes[offset : offset + 8]):
            if not -64 <= code <= 63:
                raise ValueError("INT7 code out of range")
            word |= (code & 0x7F) << (7 * index)
        packed.extend((word >> (8 * index)) & 0xFF for index in range(7))
    return list(packed)


class TestInt6CustomNode(unittest.TestCase):
    def _load_node(self):
        layouts = {}
        handlers = {}
        original_calls = []

        @dataclass(frozen=True)
        class BaseLayoutParams:
            scale: torch.Tensor
            orig_dtype: torch.dtype
            orig_shape: tuple[int, ...]

            def __post_init__(self):
                self._validate_tensor_fields()

            def _validate_tensor_fields(self):
                return None

        class QuantizedLayout:
            pass

        class QuantizedTensor:
            def __init__(self, qdata, layout_cls, params):
                self._qdata = qdata
                self._layout_cls = layout_cls
                self._params = params

            def dequantize(self):
                return layouts[self._layout_cls].dequantize(
                    self._qdata,
                    self._params,
                )

        def dequantize_args(value):
            if isinstance(value, QuantizedTensor):
                return value.dequantize()
            if isinstance(value, tuple):
                return tuple(dequantize_args(item) for item in value)
            return value

        def register_layout_class(name, cls):
            layouts[name] = cls

        def get_layout_class(name):
            return layouts[name]

        def register_layout_op(operation, layout_cls):
            def decorator(function):
                handlers[(operation, layout_cls)] = function
                return function

            return decorator

        def original_loader(
            module,
            super_load,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
            load_extra_params=False,
            future_option=None,
        ):
            original_calls.append(
                {
                    "module": module,
                    "future_option": future_option,
                }
            )

        comfy_module = types.ModuleType("comfy")
        comfy_module.__path__ = []
        quant_ops_module = types.ModuleType("comfy.quant_ops")
        quant_ops_module.QUANT_ALGOS = {}
        ops_module = types.ModuleType("comfy.ops")
        ops_module._load_quantized_module = original_loader
        comfy_module.quant_ops = quant_ops_module
        comfy_module.ops = ops_module

        kitchen_module = types.ModuleType("comfy_kitchen")
        kitchen_module.__path__ = []
        tensor_module = types.ModuleType("comfy_kitchen.tensor")
        tensor_module.BaseLayoutParams = BaseLayoutParams
        tensor_module.QuantizedLayout = QuantizedLayout
        tensor_module.QuantizedTensor = QuantizedTensor
        tensor_module.dequantize_args = dequantize_args
        tensor_module.get_layout_class = get_layout_class
        tensor_module.register_layout_class = register_layout_class
        tensor_module.register_layout_op = register_layout_op
        kitchen_module.tensor = tensor_module

        package_name = f"_potatoforge_int6_test_{id(self)}"
        module_spec = importlib.util.spec_from_file_location(
            package_name,
            NODE_DIRECTORY / "__init__.py",
            submodule_search_locations=[str(NODE_DIRECTORY)],
        )
        assert module_spec is not None
        node_module = importlib.util.module_from_spec(module_spec)

        modules = {
            "comfy": comfy_module,
            "comfy.quant_ops": quant_ops_module,
            "comfy.ops": ops_module,
            "comfy_kitchen": kitchen_module,
            "comfy_kitchen.tensor": tensor_module,
            package_name: node_module,
        }
        with patch.dict(sys.modules, modules):
            module_spec.loader.exec_module(node_module)

        return (
            node_module,
            node_module.Int6RowwiseLayout.dequantize.__globals__,
            ops_module,
            quant_ops_module,
            layouts,
            handlers,
            original_calls,
        )

    def test_reference_backend_skips_native(self):
        _, layout_globals, *_ = self._load_node()
        load_native = Mock()
        with (
            patch.dict(os.environ, {"POTATOFORGE_INT6_BACKEND": "reference"}),
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OPS": {
                        "int5_rowwise": None,
                        "int6_rowwise": None,
                        "int7_rowwise": None,
                    },
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": {
                        "int5_rowwise": False,
                        "int6_rowwise": False,
                        "int7_rowwise": False,
                    },
                    "_REFERENCE_BACKEND_LOGGED": False,
                    "load_native_cuda_library": load_native,
                },
            ),
        ):
            self.assertIsNone(
                layout_globals["_load_w6a8_cuda_unpack_op"]()
            )
            self.assertIsNone(
                layout_globals["_load_packed_cuda_unpack_op"]("int7_rowwise")
            )
        load_native.assert_not_called()

    def test_native_loader_is_default_and_cached(self):
        _, layout_globals, *_ = self._load_node()
        native_library = object()
        unpack = Mock(return_value="decoded")
        load_native = Mock(return_value=native_library)
        qdata = object()
        with (
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OPS": {
                        "int5_rowwise": None,
                        "int6_rowwise": None,
                        "int7_rowwise": None,
                    },
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": {
                        "int5_rowwise": False,
                        "int6_rowwise": False,
                        "int7_rowwise": False,
                    },
                    "_REFERENCE_BACKEND_LOGGED": False,
                    "load_native_cuda_library": load_native,
                    "_NATIVE_UNPACKERS": {
                        "int5_rowwise": layout_globals["_NATIVE_UNPACKERS"][
                            "int5_rowwise"
                        ],
                        "int6_rowwise": unpack,
                    },
                },
            ),
            patch.dict(os.environ, {}, clear=True),
        ):
            operation = layout_globals["_load_w6a8_cuda_unpack_op"]()
            self.assertIs(
                operation,
                layout_globals["_load_w6a8_cuda_unpack_op"](),
            )
            self.assertEqual(operation(qdata), "decoded")
        load_native.assert_called_once_with()
        unpack.assert_called_once_with(qdata, native_library)

    def test_native_load_failure_uses_reference_fallback(self):
        _, layout_globals, *_ = self._load_node()
        load_native = Mock(return_value=None)
        with (
            patch.dict(os.environ, {"POTATOFORGE_INT6_BACKEND": "auto"}),
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OPS": {
                        "int5_rowwise": None,
                        "int6_rowwise": None,
                        "int7_rowwise": None,
                    },
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": {
                        "int5_rowwise": False,
                        "int6_rowwise": False,
                        "int7_rowwise": False,
                    },
                    "load_native_cuda_library": load_native,
                },
            ),
        ):
            self.assertIsNone(
                layout_globals["_load_w6a8_cuda_unpack_op"]()
            )
            self.assertTrue(
                layout_globals["_NATIVE_CUDA_UNPACK_UNAVAILABLE"]["int6_rowwise"]
            )
        load_native.assert_called_once_with()

    def test_native_load_failure_is_explicit(self):
        _, layout_globals, *_ = self._load_node()
        load_native = Mock(return_value=None)
        with (
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OPS": {
                        "int5_rowwise": None,
                        "int6_rowwise": None,
                        "int7_rowwise": None,
                    },
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": {
                        "int5_rowwise": False,
                        "int6_rowwise": False,
                        "int7_rowwise": False,
                    },
                    "load_native_cuda_library": load_native,
                    "native_cuda_load_error": Mock(return_value="DLL not found"),
                },
            ),
            patch.dict(os.environ, {"POTATOFORGE_INT6_BACKEND": "native"}),
        ):
            with self.assertRaisesRegex(
                layout_globals["NativeCudaError"], "DLL not found"
            ):
                layout_globals["_load_w6a8_cuda_unpack_op"]()
            with self.assertRaisesRegex(
                layout_globals["NativeCudaError"], "DLL not found"
            ):
                layout_globals["_load_packed_cuda_unpack_op"]("int7_rowwise")
        self.assertEqual(load_native.call_count, 2)

    def test_native_unpack_failure_is_scoped_to_one_format(self):
        _, layout_globals, *_ = self._load_node()
        failed_w7 = Mock(side_effect=RuntimeError("W7 decoder failed"))
        working_w6 = Mock(return_value="decoded-w6")
        with (
            patch.dict(os.environ, {"POTATOFORGE_INT6_BACKEND": "auto"}),
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OPS": {
                        "int5_rowwise": layout_globals["_NATIVE_CUDA_UNPACK_OPS"][
                            "int5_rowwise"
                        ],
                        "int6_rowwise": working_w6,
                        "int7_rowwise": failed_w7,
                    },
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": {
                        "int5_rowwise": False,
                        "int6_rowwise": False,
                        "int7_rowwise": False,
                    },
                    "_NATIVE_CUDA_UNPACK_LIBRARY": object(),
                },
            ),
        ):
            decoded_w7 = layout_globals["_decode_for_execution"](
                torch.zeros((1, 7), dtype=torch.uint8),
                1,
                8,
                layout_globals["_INT7_SPEC"],
                "auto",
            )
            decoded_w6 = layout_globals["_decode_for_execution"](
                torch.zeros((1, 3), dtype=torch.uint8),
                1,
                4,
                layout_globals["_INT6_SPEC"],
                "auto",
            )
            self.assertEqual(decoded_w7.shape, (1, 8))
            self.assertEqual(decoded_w6, "decoded-w6")
            self.assertTrue(
                layout_globals["_NATIVE_CUDA_UNPACK_UNAVAILABLE"]["int7_rowwise"]
            )
            self.assertFalse(
                layout_globals["_NATIVE_CUDA_UNPACK_UNAVAILABLE"]["int6_rowwise"]
            )
            working_w6.assert_called_once()

    def test_invalid_backend_mode_is_explicit(self):
        _, layout_globals, *_ = self._load_node()
        with patch.dict(
            os.environ, {"POTATOFORGE_INT6_BACKEND": "legacy"}
        ):
            with self.assertRaisesRegex(ValueError, "auto, native, reference"):
                layout_globals["_load_w6a8_cuda_unpack_op"]()

    def test_int5_loader_and_torch_dequantization(self):
        node, _, ops, quant_ops, layouts, handlers, _ = self._load_node()

        self.assertIs(layouts[node.INT5_LAYOUT_NAME], node.Int5RowwiseLayout)
        self.assertEqual(
            quant_ops.QUANT_ALGOS["int5_rowwise"],
            {
                "storage_t": torch.uint8,
                "parameters": {"weight_scale"},
                "comfy_tensor_layout": node.INT5_LAYOUT_NAME,
                "quantize_input": False,
            },
        )

        codes = [(-16, -15, -1, 0, 1, 7, 14, 15), (15, 0, -8, 3, -2, 6, -16, 1)]
        module = type(
            "Module",
            (),
            {
                "factory_kwargs": {"device": torch.device("cpu"), "dtype": torch.float32},
                "_disabled_formats": set(),
                "_full_precision_mm": False,
                "_orig_shape": (2, 8),
                "register_parameter": lambda self, name, value: setattr(self, name, value),
            },
        )()
        state_dict = {
            "layer.weight": torch.tensor(
                [_pack_w5(list(row)) for row in codes],
                dtype=torch.uint8,
            ),
            "layer.weight_scale": torch.tensor([[2.0], [0.5]], dtype=torch.float32),
            "layer.comfy_quant": torch.tensor(
                list(json.dumps({"format": "int5_rowwise"}).encode()),
                dtype=torch.uint8,
            ),
        }
        missing_keys = ["layer.weight", "layer.weight_scale"]

        with patch.object(torch.nn, "Parameter", side_effect=lambda value, **_: value):
            ops._load_quantized_module(
                module,
                lambda *args: None,
                state_dict,
                "layer.",
                {},
                True,
                missing_keys,
                [],
                [],
            )

        self.assertEqual(state_dict, {})
        self.assertEqual(missing_keys, [])
        self.assertEqual(module.quant_format, "int5_rowwise")
        self.assertEqual(module.layout_type, node.INT5_LAYOUT_NAME)
        expected_weight = torch.tensor(codes, dtype=torch.float32) * torch.tensor(
            [[2.0], [0.5]]
        )
        self.assertTrue(torch.equal(module.weight.dequantize(), expected_weight))

        handler = handlers[(torch.ops.aten.linear.default, node.Int5RowwiseLayout)]
        input_tensor = torch.arange(8, dtype=torch.float32).reshape(1, 8)
        bias = torch.tensor([0.25, -0.5])
        actual = handler(None, (input_tensor, module.weight, bias), {})
        expected = torch.nn.functional.linear(input_tensor, expected_weight, bias)
        self.assertTrue(torch.equal(actual, expected))

    def test_int5_rejects_storage_scale_and_convrot_errors(self):
        node, _, _, _, _, _, _ = self._load_node()
        params = node.Int5RowwiseLayout.Params(
            scale=torch.ones((2, 1), dtype=torch.float32),
            orig_dtype=torch.float32,
            orig_shape=(2, 8),
        )
        with self.assertRaisesRegex(ValueError, "packed storage shape"):
            node.Int5RowwiseLayout.validate_storage(
                torch.zeros((2, 4), dtype=torch.uint8),
                params,
            )
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            node.validate_int5_rowwise_scale_values(
                torch.tensor([[float("nan")], [1.0]], dtype=torch.float32)
            )
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            node.Int5RowwiseLayout.Params(
                scale=torch.ones((2, 1), dtype=torch.float32),
                orig_dtype=torch.float32,
                orig_shape=(2, 8),
                convrot=True,
            )

    def test_int7_loader_and_torch_dequantization(self):
        node, _, ops, quant_ops, layouts, handlers, _ = self._load_node()

        self.assertIs(layouts[node.INT7_LAYOUT_NAME], node.Int7RowwiseLayout)
        self.assertEqual(
            quant_ops.QUANT_ALGOS["int7_rowwise"],
            {
                "storage_t": torch.uint8,
                "parameters": {"weight_scale"},
                "comfy_tensor_layout": node.INT7_LAYOUT_NAME,
                "quantize_input": False,
            },
        )

        codes = [
            (-64, -63, -1, 0, 1, 62, 63, 7, 17, -18, 23, -24, 31, -32, 5, -6),
            (63, -64, 12, -23, 31, -32, 5, -6, -11, 14, -27, 28, 2, -3, 41, -42),
        ]
        module = type(
            "Module",
            (),
            {
                "factory_kwargs": {"device": torch.device("cpu"), "dtype": torch.float32},
                "_disabled_formats": set(),
                "_full_precision_mm": False,
                "_orig_shape": (2, 16),
                "register_parameter": lambda self, name, value: setattr(self, name, value),
            },
        )()
        state_dict = {
            "layer.weight": torch.tensor(
                [_pack_w7(list(row)) for row in codes],
                dtype=torch.uint8,
            ),
            "layer.weight_scale": torch.tensor([[2.0], [0.5]], dtype=torch.float32),
            "layer.comfy_quant": torch.tensor(
                list(json.dumps({"format": "int7_rowwise"}).encode()),
                dtype=torch.uint8,
            ),
        }
        missing_keys = ["layer.weight", "layer.weight_scale"]

        with patch.object(torch.nn, "Parameter", side_effect=lambda value, **_: value):
            ops._load_quantized_module(
                module,
                lambda *args: None,
                state_dict,
                "layer.",
                {},
                True,
                missing_keys,
                [],
                [],
            )

        self.assertEqual(state_dict, {})
        self.assertEqual(missing_keys, [])
        self.assertEqual(module.quant_format, "int7_rowwise")
        self.assertEqual(module.layout_type, node.INT7_LAYOUT_NAME)
        expected_weight = torch.tensor(codes, dtype=torch.float32) * torch.tensor(
            [[2.0], [0.5]]
        )
        self.assertTrue(torch.equal(module.weight.dequantize(), expected_weight))

        handler = handlers[(torch.ops.aten.linear.default, node.Int7RowwiseLayout)]
        input_tensor = torch.arange(16, dtype=torch.float32).reshape(1, 16)
        bias = torch.tensor([0.25, -0.5])
        actual = handler(None, (input_tensor, module.weight, bias), {})
        expected = torch.nn.functional.linear(input_tensor, expected_weight, bias)
        self.assertTrue(torch.equal(actual, expected))

    def test_int7_rejects_storage_scale_shape_and_convrot_errors(self):
        node, _, _, _, _, _, _ = self._load_node()
        params = node.Int7RowwiseLayout.Params(
            scale=torch.ones((1, 1), dtype=torch.float32),
            orig_dtype=torch.float32,
            orig_shape=(1, 8),
        )
        with self.assertRaisesRegex(ValueError, "packed storage shape"):
            node.Int7RowwiseLayout.validate_storage(
                torch.zeros((1, 6), dtype=torch.uint8),
                params,
            )
        with self.assertRaisesRegex(ValueError, "rank-2 uint8"):
            node.Int7RowwiseLayout.validate_storage(
                torch.zeros((1, 7), dtype=torch.int8),
                params,
            )
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            node.Int7RowwiseLayout.validate_storage(
                torch.zeros((1, 7), dtype=torch.uint8),
                node.Int7RowwiseLayout.Params(
                    scale=torch.ones((1, 1), dtype=torch.float32),
                    orig_dtype=torch.float32,
                    orig_shape=(1, 10),
                ),
            )
        with self.assertRaisesRegex(ValueError, "float32"):
            node.Int7RowwiseLayout.Params(
                scale=torch.ones((1, 1), dtype=torch.float16),
                orig_dtype=torch.float32,
                orig_shape=(1, 8),
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            node.Int7RowwiseLayout.Params(
                scale=torch.ones((2, 1), dtype=torch.float32),
                orig_dtype=torch.float32,
                orig_shape=(1, 8),
            )
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            node.validate_int7_rowwise_scale_values(
                torch.tensor([[float("nan")]], dtype=torch.float32)
            )
        with self.assertRaisesRegex(ValueError, "boolean"):
            node._convrot_params({"convrot": 1}, "INT7")
        with self.assertRaisesRegex(ValueError, "convrot_groupsize"):
            node._convrot_params({"convrot": True}, "INT7")
        with self.assertRaisesRegex(ValueError, "divisible by 256"):
            node.Int7RowwiseLayout.Params(
                scale=torch.ones((1, 1), dtype=torch.float32),
                orig_dtype=torch.float32,
                orig_shape=(1, 128),
                convrot=True,
            )

    def test_int7_convrot_dequantization_and_linear_fallback(self):
        node, _, ops, _, _, handlers, _ = self._load_node()

        class Module:
            factory_kwargs = {"device": torch.device("cpu"), "dtype": torch.float32}
            _disabled_formats = set()
            _full_precision_mm = False
            _orig_shape = (1, 256)

            def register_parameter(self, name, value):
                setattr(self, name, value)

        module = Module()
        codes = [0] * 256
        codes[0] = 63
        state_dict = {
            "layer.weight": torch.tensor([_pack_w7(codes)], dtype=torch.uint8),
            "layer.weight_scale": torch.ones((1, 1), dtype=torch.float32),
            "layer.comfy_quant": torch.tensor(
                list(
                    json.dumps(
                        {
                            "format": "int7_rowwise",
                            "convrot": True,
                            "convrot_groupsize": 256,
                        }
                    ).encode()
                ),
                dtype=torch.uint8,
            ),
        }
        missing_keys = ["layer.weight", "layer.weight_scale"]

        with patch.object(torch.nn, "Parameter", side_effect=lambda value, **_: value):
            ops._load_quantized_module(
                module,
                lambda *args: None,
                state_dict,
                "layer.",
                {},
                True,
                missing_keys,
                [],
                [],
            )

        rotated_weight = torch.zeros((1, 256))
        rotated_weight[:, 0] = 63.0
        expected_weight = _apply_hadamard_reference(
            rotated_weight,
            group_size=256,
            output_dtype=torch.float32,
        )
        self.assertTrue(torch.allclose(module.weight.dequantize(), expected_weight))
        handler = handlers[(torch.ops.aten.linear.default, node.Int7RowwiseLayout)]
        actual = handler(None, (torch.zeros((1, 256)), module.weight, None), {})
        expected = torch.nn.functional.linear(
            torch.zeros((1, 256)),
            expected_weight,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_registers_loader_and_linear_fallback(self):
        node, _, ops, quant_ops, layouts, handlers, original_calls = self._load_node()

        self.assertIs(layouts[node.LAYOUT_NAME], node.Int6RowwiseLayout)
        self.assertIs(layouts[node.INT5_LAYOUT_NAME], node.Int5RowwiseLayout)
        placeholder_params = node.Int6RowwiseLayout.Params(
            scale=torch.zeros((2, 1), dtype=torch.float32),
            orig_dtype=torch.float32,
            orig_shape=(2, 4),
        )
        self.assertEqual(tuple(placeholder_params.scale.shape), (2, 1))
        with self.assertRaises(ValueError):
            node.validate_int6_rowwise_scale_values(placeholder_params.scale)
        self.assertEqual(
            quant_ops.QUANT_ALGOS["int6_rowwise"],
            {
                "storage_t": torch.uint8,
                "parameters": {"weight_scale"},
                "comfy_tensor_layout": node.LAYOUT_NAME,
                "quantize_input": False,
            },
        )

        class Module:
            factory_kwargs = {"device": torch.device("cpu"), "dtype": torch.float32}
            _disabled_formats = set()
            _full_precision_mm = False
            _orig_shape = (2, 256)

            def register_parameter(self, name, value):
                setattr(self, name, value)

        module = Module()
        state_dict = {
            "layer.weight": torch.cat(
                (
                    torch.tensor([[31, 0, 0], [31, 0, 0]], dtype=torch.uint8),
                    torch.zeros((2, 189), dtype=torch.uint8),
                ),
                dim=1,
            ),
            "layer.weight_scale": torch.tensor(
                [[1.0], [1.0]],
                dtype=torch.float32,
            ),
            "layer.comfy_quant": torch.tensor(
                list(
                    json.dumps(
                        {
                            "format": "int6_rowwise",
                            "convrot": True,
                            "convrot_groupsize": 256,
                        }
                    ).encode()
                ),
                dtype=torch.uint8,
            ),
        }
        missing_keys = ["layer.weight", "layer.weight_scale"]

        with patch.object(torch.nn, "Parameter", side_effect=lambda value, **_: value):
            ops._load_quantized_module(
                module,
                lambda *args: None,
                state_dict,
                "layer.",
                {},
                True,
                missing_keys,
                [],
                [],
            )

        self.assertEqual(state_dict, {})
        self.assertEqual(missing_keys, [])
        self.assertEqual(module.quant_format, "int6_rowwise")
        self.assertEqual(module.layout_type, node.LAYOUT_NAME)
        self.assertTrue(module.weight._params.convrot)
        self.assertEqual(module.weight._params.convrot_groupsize, 256)

        input_tensor = torch.zeros((1, 256))
        bias = torch.tensor([0.5, -0.5])
        handler = handlers[(torch.ops.aten.linear.default, node.Int6RowwiseLayout)]
        rotated_weight = torch.zeros((2, 256))
        rotated_weight[:, 0] = 31.0
        expected_weight = _apply_hadamard_reference(
            rotated_weight,
            group_size=256,
            output_dtype=torch.float32,
        )
        self.assertTrue(torch.allclose(module.weight.dequantize(), expected_weight))
        actual = handler(None, (input_tensor, module.weight, bias), {})
        expected = torch.nn.functional.linear(
            input_tensor,
            expected_weight,
            bias,
        )
        self.assertTrue(torch.equal(actual, expected))

        passthrough_state = {
            "layer.comfy_quant": torch.tensor(
                list(json.dumps({"format": "int8_tensorwise"}).encode()),
                dtype=torch.uint8,
            ),
        }
        ops._load_quantized_module(
            module="module",
            super_load="super_load",
            state_dict=passthrough_state,
            prefix="layer.",
            local_metadata={},
            strict=True,
            missing_keys=[],
            unexpected_keys=[],
            error_msgs=[],
            future_option="preserved",
        )
        self.assertEqual(original_calls[-1]["future_option"], "preserved")

if __name__ == "__main__":
    unittest.main()
