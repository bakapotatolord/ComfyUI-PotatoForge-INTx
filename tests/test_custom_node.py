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

    def test_prebuilt_loader_receives_the_active_device_when_native_is_disabled(self):
        _, layout_globals, *_ = self._load_node()
        sentinel = object()
        load_prebuilt = Mock(return_value=sentinel)
        with (
            patch.dict(os.environ, {"POTATOFORGE_NATIVE_CUDA": "0"}),
            patch.dict(
                layout_globals,
                {
                    "_W6A8_CUDA_UNPACK_OP": None,
                    "load_prebuilt_w6_unpack_op": load_prebuilt,
                },
            ),
        ):
            self.assertIs(
                layout_globals["_load_w6a8_cuda_unpack_op"](torch.device("cuda:0")),
                sentinel,
            )
        load_prebuilt.assert_called_once_with(torch.device("cuda:0"))

    def test_native_loader_is_default_and_cached(self):
        _, layout_globals, *_ = self._load_node()
        native_library = object()
        unpack = Mock(return_value="decoded")
        load_native = Mock(return_value=native_library)
        load_prebuilt = Mock(return_value=None)
        qdata = object()
        with (
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OP": None,
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": False,
                    "load_native_cuda_library": load_native,
                    "unpack_int6_native": unpack,
                    "load_prebuilt_w6_unpack_op": load_prebuilt,
                },
            ),
            patch.dict(os.environ, {}, clear=True),
        ):
            operation = layout_globals["_load_w6a8_cuda_unpack_op"](
                torch.device("cuda:0")
            )
            self.assertIs(
                operation,
                layout_globals["_load_w6a8_cuda_unpack_op"](
                    torch.device("cuda:0")
                ),
            )
            self.assertEqual(operation(qdata), "decoded")
        load_native.assert_called_once_with()
        load_prebuilt.assert_not_called()
        unpack.assert_called_once_with(qdata, native_library)

    def test_native_loader_can_be_disabled(self):
        _, layout_globals, *_ = self._load_node()
        fallback = object()
        load_native = Mock(return_value=object())
        load_prebuilt = Mock(return_value=fallback)
        with (
            patch.dict(os.environ, {"POTATOFORGE_NATIVE_CUDA": "0"}),
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OP": None,
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": False,
                    "_W6A8_CUDA_UNPACK_OP": None,
                    "load_native_cuda_library": load_native,
                    "load_prebuilt_w6_unpack_op": load_prebuilt,
                },
            ),
        ):
            self.assertIs(
                layout_globals["_load_w6a8_cuda_unpack_op"](
                    torch.device("cuda:0")
                ),
                fallback,
            )
        load_native.assert_not_called()
        load_prebuilt.assert_called_once_with(torch.device("cuda:0"))

    def test_native_load_failure_uses_existing_fallback(self):
        _, layout_globals, *_ = self._load_node()
        fallback = object()
        load_native = Mock(return_value=None)
        load_prebuilt = Mock(return_value=fallback)
        device = torch.device("cuda:0")
        with (
            patch.dict(
                layout_globals,
                {
                    "_NATIVE_CUDA_UNPACK_OP": None,
                    "_NATIVE_CUDA_UNPACK_LIBRARY": None,
                    "_NATIVE_CUDA_UNPACK_UNAVAILABLE": False,
                    "_W6A8_CUDA_UNPACK_OP": None,
                    "load_native_cuda_library": load_native,
                    "load_prebuilt_w6_unpack_op": load_prebuilt,
                },
            ),
            patch.dict(os.environ, {"POTATOFORGE_NATIVE_CUDA": "1"}),
        ):
            self.assertIs(
                layout_globals["_load_w6a8_cuda_unpack_op"](device),
                fallback,
            )
        load_native.assert_called_once_with()
        load_prebuilt.assert_called_once_with(device)

    def test_registers_loader_and_linear_fallback(self):
        node, _, ops, quant_ops, layouts, handlers, original_calls = self._load_node()

        self.assertIs(layouts[node.LAYOUT_NAME], node.Int6RowwiseLayout)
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
