from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from comfy_kitchen.tensor import (
    BaseLayoutParams,
    QuantizedLayout,
    QuantizedTensor,
    dequantize_args,
    register_layout_op,
)

from .native import (
    NativeCudaError,
    load_native_cuda_library,
    native_cuda_load_error,
    unpack_int5 as unpack_int5_native,
    unpack_int6 as unpack_int6_native,
    unpack_int7 as unpack_int7_native,
)


INT5_FORMAT_NAME = "int5_rowwise"
INT6_FORMAT_NAME = "int6_rowwise"
INT7_FORMAT_NAME = "int7_rowwise"
INT5_LAYOUT_NAME = "Int5RowwiseLayout"
INT6_LAYOUT_NAME = "Int6RowwiseLayout"
INT7_LAYOUT_NAME = "Int7RowwiseLayout"
LAYOUT_NAME = INT6_LAYOUT_NAME
PACKING_VERSION = 1
INT5_VALUES_PER_GROUP = 8
INT5_BYTES_PER_GROUP = 5
VALUES_PER_GROUP = 4
BYTES_PER_GROUP = 3
INT7_VALUES_PER_GROUP = 8
INT7_BYTES_PER_GROUP = 7
CONVROT_GROUP_SIZE = 256
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PackedRowwiseSpec:
    format_name: str
    label: str
    values_per_group: int
    bytes_per_group: int
    code_mask: int
    sign_bit: int


_INT5_SPEC = _PackedRowwiseSpec(
    INT5_FORMAT_NAME,
    "INT5",
    INT5_VALUES_PER_GROUP,
    INT5_BYTES_PER_GROUP,
    0x1F,
    0x10,
)
_INT6_SPEC = _PackedRowwiseSpec(
    INT6_FORMAT_NAME,
    "INT6",
    VALUES_PER_GROUP,
    BYTES_PER_GROUP,
    0x3F,
    0x20,
)
_INT7_SPEC = _PackedRowwiseSpec(
    INT7_FORMAT_NAME,
    "INT7",
    INT7_VALUES_PER_GROUP,
    INT7_BYTES_PER_GROUP,
    0x7F,
    0x40,
)
_NATIVE_UNPACKERS = {
    INT5_FORMAT_NAME: unpack_int5_native,
    INT6_FORMAT_NAME: unpack_int6_native,
    INT7_FORMAT_NAME: unpack_int7_native,
}

_NATIVE_CUDA_UNPACK_OPS: dict[str, Any | None] = {
    INT5_FORMAT_NAME: None,
    INT6_FORMAT_NAME: None,
    INT7_FORMAT_NAME: None,
}
_NATIVE_CUDA_UNPACK_LIBRARY: Any | None = None
_NATIVE_CUDA_UNPACK_UNAVAILABLE = {
    INT5_FORMAT_NAME: False,
    INT6_FORMAT_NAME: False,
    INT7_FORMAT_NAME: False,
}
_REFERENCE_BACKEND_LOGGED = False
_PACKED_ROWWISE_KITCHEN_FAILED_SHAPES: set[tuple[int, int, int, bool]] = set()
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


def _backend_mode() -> str:
    mode = os.environ.get("POTATOFORGE_INT6_BACKEND", "auto").strip().lower()
    if mode not in {"auto", "native", "reference"}:
        raise ValueError(
            "POTATOFORGE_INT6_BACKEND must be one of: auto, native, reference"
        )
    return mode


def _native_backend_error() -> NativeCudaError:
    detail = native_cuda_load_error() or "native CUDA library is unavailable"
    return NativeCudaError(f"PotatoForge native CUDA backend unavailable: {detail}")


def _load_packed_cuda_unpack_op(format_name: str) -> Any | None:
    """Load the format-specific decoder or return None for Torch/reference."""

    global _NATIVE_CUDA_UNPACK_LIBRARY, _REFERENCE_BACKEND_LOGGED

    mode = _backend_mode()
    if mode == "reference":
        if not _REFERENCE_BACKEND_LOGGED:
            _LOGGER.info("PotatoForge packed rowwise backend: Torch/reference")
            _REFERENCE_BACKEND_LOGGED = True
        return None

    if _NATIVE_CUDA_UNPACK_UNAVAILABLE[format_name]:
        if mode == "native":
            raise _native_backend_error()
        return None

    if _NATIVE_CUDA_UNPACK_LIBRARY is None:
        _NATIVE_CUDA_UNPACK_LIBRARY = load_native_cuda_library()
    if _NATIVE_CUDA_UNPACK_LIBRARY is not None:
        unpack_op = _NATIVE_CUDA_UNPACK_OPS[format_name]
        if unpack_op is None:
            native_unpack = _NATIVE_UNPACKERS[format_name]
            library = _NATIVE_CUDA_UNPACK_LIBRARY
            unpack_op = lambda qdata: native_unpack(qdata, library)
            _NATIVE_CUDA_UNPACK_OPS[format_name] = unpack_op
        return unpack_op

    _NATIVE_CUDA_UNPACK_UNAVAILABLE[format_name] = True
    if mode == "native":
        raise _native_backend_error()
    return None


def _load_w6a8_cuda_unpack_op() -> Any | None:
    """Compatibility wrapper for the existing W6 private helper."""

    return _load_packed_cuda_unpack_op(INT6_FORMAT_NAME)


def _validate_rowwise_scale_values(scale: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError(f"{label} rowwise scales must be finite and positive.")


def validate_int5_rowwise_scale_values(scale: torch.Tensor) -> None:
    _validate_rowwise_scale_values(scale, "INT5")


def validate_int6_rowwise_scale_values(scale: torch.Tensor) -> None:
    _validate_rowwise_scale_values(scale, "INT6")


def validate_int7_rowwise_scale_values(scale: torch.Tensor) -> None:
    _validate_rowwise_scale_values(scale, "INT7")


def _physical_shape(params: _PackedRowwiseParams) -> tuple[int, int]:
    if params.transposed:
        return params.orig_shape[1], params.orig_shape[0]
    return params.orig_shape[0], params.orig_shape[1]


def _validate_storage(
    qdata: torch.Tensor,
    params: _PackedRowwiseParams,
    spec: _PackedRowwiseSpec,
) -> tuple[int, int]:
    if qdata.dtype != torch.uint8 or qdata.ndim != 2:
        raise ValueError(
            f"{spec.label} rowwise storage must be a rank-2 uint8 tensor."
        )

    out_features, in_features = _physical_shape(params)
    if in_features % spec.values_per_group != 0:
        raise ValueError(
            f"{spec.label} rowwise input features must be divisible by "
            f"{spec.values_per_group}."
        )

    expected_shape = (
        out_features,
        (in_features // spec.values_per_group) * spec.bytes_per_group,
    )
    if tuple(qdata.shape) != expected_shape:
        raise ValueError(
            f"{spec.label} rowwise packed storage shape does not match the logical "
            f"shape: expected {expected_shape}, got {tuple(qdata.shape)}."
        )
    return out_features, in_features


def _unpack_w6_codes(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Expand packed signed W6 values into an INT8 matrix on the same device."""

    group_count = in_features // VALUES_PER_GROUP
    packed_bytes = qdata.to(torch.int64).reshape(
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
            packed_word & _INT6_SPEC.code_mask,
            (packed_word >> 6) & _INT6_SPEC.code_mask,
            (packed_word >> 12) & _INT6_SPEC.code_mask,
            (packed_word >> 18) & _INT6_SPEC.code_mask,
        ),
        dim=-1,
    ).reshape(out_features, in_features)
    return torch.where(
        unsigned_codes < _INT6_SPEC.sign_bit,
        unsigned_codes,
        unsigned_codes - (_INT6_SPEC.sign_bit * 2),
    ).to(torch.int8)


def _unpack_w5_codes(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Expand packed signed W5 values into an INT8 matrix on the same device."""

    group_count = in_features // INT5_VALUES_PER_GROUP
    packed_bytes = qdata.to(torch.int64).reshape(
        out_features,
        group_count,
        INT5_BYTES_PER_GROUP,
    )
    packed_word = (
        packed_bytes[:, :, 0]
        | (packed_bytes[:, :, 1] << 8)
        | (packed_bytes[:, :, 2] << 16)
        | (packed_bytes[:, :, 3] << 24)
        | (packed_bytes[:, :, 4] << 32)
    )
    unsigned_codes = torch.stack(
        (
            packed_word & _INT5_SPEC.code_mask,
            (packed_word >> 5) & _INT5_SPEC.code_mask,
            (packed_word >> 10) & _INT5_SPEC.code_mask,
            (packed_word >> 15) & _INT5_SPEC.code_mask,
            (packed_word >> 20) & _INT5_SPEC.code_mask,
            (packed_word >> 25) & _INT5_SPEC.code_mask,
            (packed_word >> 30) & _INT5_SPEC.code_mask,
            (packed_word >> 35) & _INT5_SPEC.code_mask,
        ),
        dim=-1,
    ).reshape(out_features, in_features)
    return torch.where(
        unsigned_codes < _INT5_SPEC.sign_bit,
        unsigned_codes,
        unsigned_codes - (_INT5_SPEC.sign_bit * 2),
    ).to(torch.int8)


def _unpack_w7_codes(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Expand packed signed W7 values into an INT8 matrix on the same device."""

    group_count = in_features // INT7_VALUES_PER_GROUP
    packed_bytes = qdata.to(torch.int64).reshape(
        out_features,
        group_count,
        INT7_BYTES_PER_GROUP,
    )
    packed_word = (
        packed_bytes[:, :, 0]
        | (packed_bytes[:, :, 1] << 8)
        | (packed_bytes[:, :, 2] << 16)
        | (packed_bytes[:, :, 3] << 24)
        | (packed_bytes[:, :, 4] << 32)
        | (packed_bytes[:, :, 5] << 40)
        | (packed_bytes[:, :, 6] << 48)
    )
    unsigned_codes = torch.stack(
        (
            packed_word & _INT7_SPEC.code_mask,
            (packed_word >> 7) & _INT7_SPEC.code_mask,
            (packed_word >> 14) & _INT7_SPEC.code_mask,
            (packed_word >> 21) & _INT7_SPEC.code_mask,
            (packed_word >> 28) & _INT7_SPEC.code_mask,
            (packed_word >> 35) & _INT7_SPEC.code_mask,
            (packed_word >> 42) & _INT7_SPEC.code_mask,
            (packed_word >> 49) & _INT7_SPEC.code_mask,
        ),
        dim=-1,
    ).reshape(out_features, in_features)
    return torch.where(
        unsigned_codes < _INT7_SPEC.sign_bit,
        unsigned_codes,
        unsigned_codes - (_INT7_SPEC.sign_bit * 2),
    ).to(torch.int8)


def _unpack_codes(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
    spec: _PackedRowwiseSpec,
) -> torch.Tensor:
    if spec is _INT5_SPEC:
        return _unpack_w5_codes(qdata, out_features, in_features)
    if spec is _INT6_SPEC:
        return _unpack_w6_codes(qdata, out_features, in_features)
    if spec is _INT7_SPEC:
        return _unpack_w7_codes(qdata, out_features, in_features)
    raise AssertionError(f"unsupported packed rowwise format: {spec.format_name}")


def _decode_for_execution(
    qdata: torch.Tensor,
    out_features: int,
    in_features: int,
    spec: _PackedRowwiseSpec,
    backend_mode: str,
) -> torch.Tensor:
    if backend_mode == "reference" or _NATIVE_CUDA_UNPACK_UNAVAILABLE[spec.format_name]:
        if backend_mode == "native" and _NATIVE_CUDA_UNPACK_UNAVAILABLE[spec.format_name]:
            raise _native_backend_error()
        return _unpack_codes(qdata, out_features, in_features, spec)

    try:
        unpack_op = _load_packed_cuda_unpack_op(spec.format_name)
        if unpack_op is None:
            return _unpack_codes(qdata, out_features, in_features, spec)
        return unpack_op(qdata.contiguous())
    except NativeCudaError:
        if backend_mode == "native":
            raise
        _NATIVE_CUDA_UNPACK_UNAVAILABLE[spec.format_name] = True
        _LOGGER.exception(
            "%s native CUDA unpack unavailable; using the Torch/reference decoder.",
            spec.label,
        )
        return _unpack_codes(qdata, out_features, in_features, spec)
    except Exception:
        if backend_mode == "native":
            raise
        _NATIVE_CUDA_UNPACK_UNAVAILABLE[spec.format_name] = True
        _LOGGER.exception(
            "%s native CUDA unpack failed; using the Torch/reference decoder.",
            spec.label,
        )
        return _unpack_codes(qdata, out_features, in_features, spec)


def _try_packed_rowwise_kitchen_linear(
    input_tensor: torch.Tensor,
    weight: QuantizedTensor,
    bias: torch.Tensor | None,
    out_features: int,
    in_features: int,
    spec: _PackedRowwiseSpec,
) -> torch.Tensor | None:
    """Run packed rowwise formats through unpacking and Kitchen INT8 linear."""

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
    if shape in _PACKED_ROWWISE_KITCHEN_FAILED_SHAPES:
        return None

    backend_mode = _backend_mode()
    try:
        _validate_storage(weight._qdata, weight._params, spec)
        activations = input_tensor.reshape(activation_rows, in_features).contiguous()
        int8_weight = _decode_for_execution(
            weight._qdata,
            out_features,
            in_features,
            spec,
            backend_mode,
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
    except (NativeCudaError, ValueError):
        raise
    except Exception:
        _PACKED_ROWWISE_KITCHEN_FAILED_SHAPES.add(shape)
        _LOGGER.exception(
            "%s CUDA Kitchen path unavailable; using torch linear.",
            spec.label,
        )
        return None


def _try_w6a8_kitchen_linear(
    input_tensor: torch.Tensor,
    weight: QuantizedTensor,
    bias: torch.Tensor | None,
    out_features: int,
    in_features: int,
) -> torch.Tensor | None:
    """Compatibility wrapper for the existing W6 private helper."""

    return _try_packed_rowwise_kitchen_linear(
        input_tensor,
        weight,
        bias,
        out_features,
        in_features,
        _INT6_SPEC,
    )


@dataclass(frozen=True)
class _PackedRowwiseParams(BaseLayoutParams):
    packing_version: int = PACKING_VERSION
    transposed: bool = False
    convrot: bool = False
    convrot_groupsize: int = CONVROT_GROUP_SIZE
    _spec: ClassVar[_PackedRowwiseSpec] = _INT6_SPEC

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.packing_version != PACKING_VERSION:
            raise ValueError(
                f"Unsupported {self._spec.label} packing version "
                f"{self.packing_version!r}."
            )
        if self.convrot and self.convrot_groupsize != CONVROT_GROUP_SIZE:
            raise ValueError(
                f"{self._spec.label} ConvRot requires group size "
                f"{CONVROT_GROUP_SIZE}."
            )

    def _validate_tensor_fields(self) -> None:
        label = self._spec.label
        if self.scale.dtype != torch.float32 or self.scale.ndim != 2:
            raise ValueError(f"{label} rowwise scales must be a rank-2 float32 tensor.")

        if (
            len(self.orig_shape) != 2
            or any(type(dimension) is not int for dimension in self.orig_shape)
            or any(dimension < 0 for dimension in self.orig_shape)
        ):
            raise ValueError(
                f"{label} rowwise logical shape must be two non-negative integers."
            )

        physical_out_features = (
            self.orig_shape[1] if self.transposed else self.orig_shape[0]
        )
        expected_shape = (physical_out_features, 1)
        if tuple(self.scale.shape) != expected_shape:
            raise ValueError(
                f"{label} rowwise scales must have shape "
                f"{expected_shape}, got {tuple(self.scale.shape)}."
            )
        input_features = self.orig_shape[0] if self.transposed else self.orig_shape[1]
        if self.convrot and input_features % CONVROT_GROUP_SIZE != 0:
            raise ValueError(
                f"{label} ConvRot input features must be divisible by "
                f"{CONVROT_GROUP_SIZE}."
            )

    def _tensor_fields(self) -> list[str]:
        return ["scale"]


@dataclass(frozen=True)
class _Int5RowwiseParams(_PackedRowwiseParams):
    _spec: ClassVar[_PackedRowwiseSpec] = _INT5_SPEC


@dataclass(frozen=True)
class _Int6RowwiseParams(_PackedRowwiseParams):
    _spec: ClassVar[_PackedRowwiseSpec] = _INT6_SPEC


@dataclass(frozen=True)
class _Int7RowwiseParams(_PackedRowwiseParams):
    _spec: ClassVar[_PackedRowwiseSpec] = _INT7_SPEC


class _PackedRowwiseLayout(QuantizedLayout):
    """Shared execution mechanics for the fixed packed rowwise formats."""

    QUANTIZES_INPUT = False
    _SPEC: ClassVar[_PackedRowwiseSpec]
    Params: type[_PackedRowwiseParams]

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, _PackedRowwiseParams]:
        raise NotImplementedError(
            f"{cls._SPEC.label}RowwiseLayout loads pre-packed checkpoints only."
        )

    @classmethod
    def validate_storage(
        cls,
        qdata: torch.Tensor,
        params: _PackedRowwiseParams,
    ) -> tuple[int, int]:
        return _validate_storage(qdata, params, cls._SPEC)

    @classmethod
    def dequantize(
        cls,
        qdata: torch.Tensor,
        params: _PackedRowwiseParams,
    ) -> torch.Tensor:
        out_features, in_features = _validate_storage(qdata, params, cls._SPEC)
        signed_codes = _unpack_codes(qdata, out_features, in_features, cls._SPEC)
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
        params: _PackedRowwiseParams,
    ) -> dict[str, torch.Tensor]:
        return {"": qdata, "_scale": params.scale}

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        return {
            "packing_version": qtensor._params.packing_version,
            "convrot": qtensor._params.convrot,
            "convrot_groupsize": qtensor._params.convrot_groupsize,
        }


class Int5RowwiseLayout(_PackedRowwiseLayout):
    """Packed rowwise W5 with CUDA-unpack Kitchen INT8 execution."""

    _SPEC = _INT5_SPEC
    Params = _Int5RowwiseParams


class Int6RowwiseLayout(_PackedRowwiseLayout):
    """Packed rowwise W6 with CUDA-unpack Kitchen INT8 execution."""

    _SPEC = _INT6_SPEC
    Params = _Int6RowwiseParams


class Int7RowwiseLayout(_PackedRowwiseLayout):
    """Packed rowwise W7 with CUDA-unpack Kitchen INT8 execution."""

    _SPEC = _INT7_SPEC
    Params = _Int7RowwiseParams


def _handle_packed_rowwise_linear(
    layout_cls: type[_PackedRowwiseLayout],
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
    kitchen_output = _try_packed_rowwise_kitchen_linear(
        input_tensor,
        weight,
        bias,
        out_features,
        in_features,
        layout_cls._SPEC,
    )
    if kitchen_output is not None:
        return kitchen_output
    reconstructed_weight = weight.dequantize().to(dtype=input_tensor.dtype)
    if bias is not None and bias.dtype != input_tensor.dtype:
        bias = bias.to(dtype=input_tensor.dtype)
    return torch.nn.functional.linear(input_tensor, reconstructed_weight, bias)


@register_layout_op(torch.ops.aten.linear.default, Int5RowwiseLayout)
def _handle_int5_rowwise_linear(
    _qt: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    return _handle_packed_rowwise_linear(Int5RowwiseLayout, args, kwargs)


@register_layout_op(torch.ops.aten.linear.default, Int6RowwiseLayout)
def _handle_int6_rowwise_linear(
    _qt: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    return _handle_packed_rowwise_linear(Int6RowwiseLayout, args, kwargs)


@register_layout_op(torch.ops.aten.linear.default, Int7RowwiseLayout)
def _handle_int7_rowwise_linear(
    _qt: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    return _handle_packed_rowwise_linear(Int7RowwiseLayout, args, kwargs)
