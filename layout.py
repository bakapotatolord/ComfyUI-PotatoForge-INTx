from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from comfy_kitchen.tensor import (
    BaseLayoutParams,
    QuantizedLayout,
    QuantizedTensor,
    dequantize_args,
    register_layout_op,
)

from .native import load_native_cuda_library, unpack_int6 as unpack_int6_native
from .prebuilt import load_prebuilt_w6_unpack_op


LAYOUT_NAME = "Int6RowwiseLayout"
PACKING_VERSION = 1
VALUES_PER_GROUP = 4
BYTES_PER_GROUP = 3
CONVROT_GROUP_SIZE = 256
_LOGGER = logging.getLogger(__name__)
_W6A8_CUDA_UNPACK_OP: Any | None = None
_W6A8_CUDA_UNPACK_UNAVAILABLE = False
_NATIVE_CUDA_UNPACK_OP: Any | None = None
_NATIVE_CUDA_UNPACK_LIBRARY: Any | None = None
_NATIVE_CUDA_UNPACK_UNAVAILABLE = False
_W6A8_KITCHEN_FAILED_SHAPES: set[tuple[int, int, int, bool]] = set()
_CONVROT_HADAMARD: dict[torch.device, torch.Tensor] = {}


def _apply_convrot(weights: torch.Tensor) -> torch.Tensor:
    """Apply Comfy's fixed normalized Hadamard rotation for the fallback."""

    hadamard = _CONVROT_HADAMARD.get(weights.device)
    if hadamard is None:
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
        while hadamard.shape[0] < CONVROT_GROUP_SIZE:
            hadamard = torch.kron(hadamard, base)
        hadamard = hadamard / CONVROT_GROUP_SIZE**0.5
        _CONVROT_HADAMARD[weights.device] = hadamard
    return (weights.float().reshape(-1, CONVROT_GROUP_SIZE) @ hadamard.T).reshape(
        weights.shape
    )


def _kitchen_dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    raise ValueError(f"Unsupported Kitchen INT8 output dtype: {dtype}")


def _load_w6a8_cuda_unpack_op(device: torch.device) -> Any | None:
    """Load the standalone decoder by default, then the existing packaged decoder."""

    global _W6A8_CUDA_UNPACK_OP, _W6A8_CUDA_UNPACK_UNAVAILABLE
    global _NATIVE_CUDA_UNPACK_OP, _NATIVE_CUDA_UNPACK_LIBRARY
    global _NATIVE_CUDA_UNPACK_UNAVAILABLE

    if os.environ.get("POTATOFORGE_NATIVE_CUDA", "1") != "0":
        if not _NATIVE_CUDA_UNPACK_UNAVAILABLE:
            if _NATIVE_CUDA_UNPACK_LIBRARY is None:
                _NATIVE_CUDA_UNPACK_LIBRARY = load_native_cuda_library()
            if _NATIVE_CUDA_UNPACK_LIBRARY is not None:
                if _NATIVE_CUDA_UNPACK_OP is None:
                    _NATIVE_CUDA_UNPACK_OP = lambda qdata: unpack_int6_native(
                        qdata,
                        _NATIVE_CUDA_UNPACK_LIBRARY,
                    )
                return _NATIVE_CUDA_UNPACK_OP
            _NATIVE_CUDA_UNPACK_UNAVAILABLE = True

    if _W6A8_CUDA_UNPACK_OP is None:
        _W6A8_CUDA_UNPACK_OP = load_prebuilt_w6_unpack_op(device)
    if _W6A8_CUDA_UNPACK_OP is None and os.environ.get("POTATOFORGE_W6A8_JIT") == "1":
        try:
            from torch.utils.cpp_extension import load

            load(
                name="potatoforge_int6_unpack_jit",
                sources=[
                    str(Path(__file__).with_name("int6_unpack.cpp")),
                    str(Path(__file__).with_name("int6_unpack.cu")),
                ],
                extra_cflags=["/Zc:preprocessor"],
                extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
                with_cuda=True,
                is_python_module=False,
                verbose=False,
            )
            _W6A8_CUDA_UNPACK_OP = torch.ops.potatoforge_int6.unpack
        except Exception:
            _W6A8_CUDA_UNPACK_UNAVAILABLE = True
            raise
    if _W6A8_CUDA_UNPACK_OP is None:
        _LOGGER.warning(
            "No matching W6 CUDA prebuilt; using the Torch decoder. "
            "Set POTATOFORGE_W6A8_JIT=1 only for developer builds."
        )
        _W6A8_CUDA_UNPACK_UNAVAILABLE = True
    return _W6A8_CUDA_UNPACK_OP


def validate_int6_rowwise_scale_values(scale: torch.Tensor) -> None:
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError("INT6 rowwise scales must be finite and positive.")


def _physical_shape(params: Int6RowwiseLayout.Params) -> tuple[int, int]:
    if params.transposed:
        return params.orig_shape[1], params.orig_shape[0]
    return params.orig_shape[0], params.orig_shape[1]


def _validate_storage(
    qdata: torch.Tensor,
    params: Int6RowwiseLayout.Params,
) -> tuple[int, int]:
    if qdata.dtype != torch.uint8 or qdata.ndim != 2:
        raise ValueError("INT6 rowwise storage must be a rank-2 uint8 tensor.")

    out_features, in_features = _physical_shape(params)
    if in_features % VALUES_PER_GROUP != 0:
        raise ValueError("INT6 rowwise input features must be divisible by 4.")

    expected_shape = (
        out_features,
        (in_features // VALUES_PER_GROUP) * BYTES_PER_GROUP,
    )
    if tuple(qdata.shape) != expected_shape:
        raise ValueError(
            "INT6 rowwise packed storage shape does not match the logical shape: "
            f"expected {expected_shape}, got {tuple(qdata.shape)}."
        )
    return out_features, in_features


def _unpack_w6_codes(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Expand packed signed W6 values into an INT8 matrix on the same device."""

    group_count = in_features // VALUES_PER_GROUP
    packed_bytes = qdata.to(torch.int32).reshape(
        out_features,
        group_count,
        BYTES_PER_GROUP,
    )
    packed_word = (
        packed_bytes[:, :, 0]
        | (packed_bytes[:, :, 1] << 8)
        | (packed_bytes[:, :, 2] << 16)
    )
    unsigned_codes = torch.stack(
        (
            packed_word & 0x3F,
            (packed_word >> 6) & 0x3F,
            (packed_word >> 12) & 0x3F,
            (packed_word >> 18) & 0x3F,
        ),
        dim=-1,
    ).reshape(out_features, in_features)
    return torch.where(
        unsigned_codes < 32,
        unsigned_codes,
        unsigned_codes - 64,
    ).to(torch.int8)


def _try_w6a8_kitchen_linear(
    input_tensor: torch.Tensor,
    weight: QuantizedTensor,
    bias: torch.Tensor | None,
    out_features: int,
    in_features: int,
) -> torch.Tensor | None:
    """Run packed W6 through CUDA unpacking and Kitchen's INT8 linear op."""

    global _W6A8_CUDA_UNPACK_UNAVAILABLE

    if (
        input_tensor.ndim < 1
        or input_tensor.shape[-1] != in_features
        or input_tensor.device.type != "cuda"
        or input_tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or in_features % 16 != 0
        or weight._params.transposed
        or not hasattr(torch.ops.comfy_kitchen, "int8_linear")
    ):
        return None

    activation_rows = input_tensor.numel() // in_features
    shape = (activation_rows, out_features, in_features, weight._params.convrot)
    if shape in _W6A8_KITCHEN_FAILED_SHAPES:
        return None

    try:
        _validate_storage(weight._qdata, weight._params)
        activations = input_tensor.reshape(activation_rows, in_features).contiguous()
        if _W6A8_CUDA_UNPACK_UNAVAILABLE:
            int8_weight = _unpack_w6_codes(
                weight._qdata.contiguous(), out_features, in_features
            )
        else:
            try:
                unpack_op = _load_w6a8_cuda_unpack_op(input_tensor.device)
                if unpack_op is None:
                    int8_weight = _unpack_w6_codes(
                        weight._qdata.contiguous(), out_features, in_features
                    )
                else:
                    int8_weight = unpack_op(weight._qdata.contiguous())
            except Exception:
                _W6A8_CUDA_UNPACK_UNAVAILABLE = True
                _LOGGER.exception("W6 CUDA unpack unavailable; using the torch decoder.")
                int8_weight = _unpack_w6_codes(
                    weight._qdata.contiguous(), out_features, in_features
                )
        kitchen_bias = bias
        if kitchen_bias is not None and kitchen_bias.dtype != input_tensor.dtype:
            kitchen_bias = kitchen_bias.to(dtype=input_tensor.dtype)
        output = torch.ops.comfy_kitchen.int8_linear(
            activations,
            int8_weight.contiguous(),
            weight._params.scale.to(device=input_tensor.device).contiguous(),
            kitchen_bias,
            _kitchen_dtype_code(input_tensor.dtype),
            weight._params.convrot,
            weight._params.convrot_groupsize,
        )
        return output.reshape(*input_tensor.shape[:-1], out_features)
    except Exception:
        _W6A8_KITCHEN_FAILED_SHAPES.add(shape)
        _LOGGER.exception("W6 CUDA Kitchen path unavailable; using torch linear.")
        return None


class Int6RowwiseLayout(QuantizedLayout):
    """Packed rowwise W6 with CUDA-unpack Kitchen INT8 execution."""

    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        packing_version: int = PACKING_VERSION
        transposed: bool = False
        convrot: bool = False
        convrot_groupsize: int = CONVROT_GROUP_SIZE

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.packing_version != PACKING_VERSION:
                raise ValueError(
                    f"Unsupported INT6 packing version {self.packing_version!r}."
                )
            if self.convrot and self.convrot_groupsize != CONVROT_GROUP_SIZE:
                raise ValueError(
                    "INT6 ConvRot requires group size "
                    f"{CONVROT_GROUP_SIZE}."
                )

        def _validate_tensor_fields(self) -> None:
            if self.scale.dtype != torch.float32 or self.scale.ndim != 2:
                raise ValueError("INT6 rowwise scales must be a rank-2 float32 tensor.")

            if (
                len(self.orig_shape) != 2
                or any(type(dimension) is not int for dimension in self.orig_shape)
                or any(dimension < 0 for dimension in self.orig_shape)
            ):
                raise ValueError("INT6 rowwise logical shape must be two non-negative integers.")

            physical_out_features = (
                self.orig_shape[1] if self.transposed else self.orig_shape[0]
            )
            expected_shape = (physical_out_features, 1)
            if tuple(self.scale.shape) != expected_shape:
                raise ValueError(
                    "INT6 rowwise scales must have shape "
                    f"{expected_shape}, got {tuple(self.scale.shape)}."
                )
            input_features = (
                self.orig_shape[0] if self.transposed else self.orig_shape[1]
            )
            if self.convrot and input_features % CONVROT_GROUP_SIZE != 0:
                raise ValueError(
                    "INT6 ConvRot input features must be divisible by "
                    f"{CONVROT_GROUP_SIZE}."
                )

        def _tensor_fields(self) -> list[str]:
            return ["scale"]

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, Params]:
        raise NotImplementedError(
            "Int6RowwiseLayout loads pre-packed checkpoints only."
        )

    @classmethod
    def dequantize(
        cls,
        qdata: torch.Tensor,
        params: Params,
    ) -> torch.Tensor:
        out_features, in_features = _validate_storage(qdata, params)
        signed_codes = _unpack_w6_codes(qdata, out_features, in_features)
        scale = params.scale.to(device=qdata.device)
        weights = signed_codes.float() * scale
        if params.convrot:
            weights = _apply_convrot(weights)
        return weights.to(params.orig_dtype)

    @classmethod
    def get_plain_tensors(
        cls,
        qtensor: QuantizedTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return qtensor._qdata, qtensor._params.scale

    @classmethod
    def state_dict_tensors(
        cls,
        qdata: torch.Tensor,
        params: Params,
    ) -> dict[str, torch.Tensor]:
        return {"": qdata, "_scale": params.scale}

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        return {
            "packing_version": qtensor._params.packing_version,
            "convrot": qtensor._params.convrot,
            "convrot_groupsize": qtensor._params.convrot_groupsize,
        }


@register_layout_op(torch.ops.aten.linear.default, Int6RowwiseLayout)
def _handle_int6_rowwise_linear(
    _qt: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    if not isinstance(weight, QuantizedTensor):
        return torch.nn.functional.linear(*dequantize_args((input_tensor, weight, bias)))

    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()
    out_features, in_features = _physical_shape(weight._params)
    kitchen_output = _try_w6a8_kitchen_linear(
        input_tensor,
        weight,
        bias,
        out_features,
        in_features,
    )
    if kitchen_output is not None:
        return kitchen_output
    reconstructed_weight = weight.dequantize().to(dtype=input_tensor.dtype)
    if bias is not None and bias.dtype != input_tensor.dtype:
        bias = bias.to(dtype=input_tensor.dtype)
    return torch.nn.functional.linear(input_tensor, reconstructed_weight, bias)
