from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Callable, MutableMapping
from typing import Any

import torch

from comfy.quant_ops import QUANT_ALGOS
from comfy_kitchen.tensor import (
    QuantizedTensor,
    get_layout_class,
    register_layout_class,
)

import comfy.ops as comfy_ops

from .layout import (
    CONVROT_GROUP_SIZE,
    INT5_FORMAT_NAME,
    INT5_LAYOUT_NAME,
    INT6_FORMAT_NAME,
    INT6_LAYOUT_NAME,
    INT7_FORMAT_NAME,
    INT7_LAYOUT_NAME,
    Int5RowwiseLayout,
    Int6RowwiseLayout,
    Int7RowwiseLayout,
    validate_int5_rowwise_scale_values,
    validate_int6_rowwise_scale_values,
    validate_int7_rowwise_scale_values,
)


FORMAT_NAME = INT6_FORMAT_NAME
LAYOUT_NAME = INT6_LAYOUT_NAME
_PATCH_FLAG = "_potatoforge_int6_patch"
_LOGGER = logging.getLogger(__name__)
_FORMAT_REGISTRATIONS: dict[str, dict[str, Any]] = {
    INT5_FORMAT_NAME: {
        "label": "INT5",
        "layout_name": INT5_LAYOUT_NAME,
        "layout_cls": Int5RowwiseLayout,
        "validate_scale": validate_int5_rowwise_scale_values,
    },
    INT6_FORMAT_NAME: {
        "label": "INT6",
        "layout_name": INT6_LAYOUT_NAME,
        "layout_cls": Int6RowwiseLayout,
        "validate_scale": validate_int6_rowwise_scale_values,
    },
    INT7_FORMAT_NAME: {
        "label": "INT7",
        "layout_name": INT7_LAYOUT_NAME,
        "layout_cls": Int7RowwiseLayout,
        "validate_scale": validate_int7_rowwise_scale_values,
    },
}


def _convrot_params(
    layer_conf: dict[str, Any],
    label: str,
) -> tuple[bool, int]:
    convrot = layer_conf.get("convrot", False)
    if type(convrot) is not bool:
        raise ValueError(f"{label} ConvRot marker must use a boolean convrot field.")
    if not convrot:
        return False, CONVROT_GROUP_SIZE

    group_size = layer_conf.get("convrot_groupsize")
    if type(group_size) is not int or group_size != CONVROT_GROUP_SIZE:
        raise ValueError(
            f"{label} ConvRot requires convrot_groupsize "
            f"{CONVROT_GROUP_SIZE}."
        )
    return True, group_size


def _load_packed_rowwise_module(
    *,
    format_name: str,
    layer_conf: dict[str, Any],
    **arguments: Any,
) -> None:
    registration = _FORMAT_REGISTRATIONS[format_name]
    module: Any = arguments["module"]
    super_load: Callable[..., Any] = arguments["super_load"]
    state_dict: MutableMapping[str, Any] = arguments["state_dict"]
    prefix: str = arguments["prefix"]
    local_metadata: Any = arguments["local_metadata"]
    strict: bool = arguments["strict"]
    missing_keys: list[str] = arguments["missing_keys"]
    unexpected_keys: list[str] = arguments["unexpected_keys"]
    error_msgs: list[str] = arguments["error_msgs"]
    load_extra_params: bool = arguments["load_extra_params"]

    device = module.factory_kwargs["device"]
    compute_dtype = module.factory_kwargs["dtype"]
    layer_name = prefix.rstrip(".")
    weight_key = f"{prefix}weight"

    weight = state_dict.pop(weight_key, None)
    if weight is None:
        _LOGGER.warning("Missing weight for layer %s", layer_name)
        module.weight = None
        return

    manually_loaded_keys = [weight_key]

    def pop_scale(name: str) -> Any:
        key = f"{prefix}{name}"
        value = state_dict.pop(key, None)
        if value is not None:
            value = value.to(device=device)
            manually_loaded_keys.append(key)
        return value

    state_dict.pop(f"{prefix}comfy_quant", None)
    module.quant_format = format_name
    module._full_precision_mm_config = layer_conf.get(
        "full_precision_matrix_mult",
        False,
    )
    if not module._full_precision_mm:
        module._full_precision_mm = module._full_precision_mm_config
    if format_name in module._disabled_formats:
        module._full_precision_mm = True

    scale = pop_scale("weight_scale")
    if scale is None:
        raise ValueError(
            f"Missing {registration['label']} rowwise weight scale for layer "
            f"{layer_name}"
        )

    qconfig = QUANT_ALGOS[format_name]
    module.layout_type = qconfig["comfy_tensor_layout"]
    layout_cls = get_layout_class(module.layout_type)
    convrot, convrot_groupsize = _convrot_params(
        layer_conf,
        registration["label"],
    )
    params = layout_cls.Params(
        scale=scale,
        orig_dtype=compute_dtype,
        orig_shape=module._orig_shape,
        convrot=convrot,
        convrot_groupsize=convrot_groupsize,
    )
    registration["validate_scale"](params.scale)
    layout_cls.validate_storage(weight, params)
    module.weight = torch.nn.Parameter(
        QuantizedTensor(
            weight.to(device=device, dtype=qconfig["storage_t"]),
            module.layout_type,
            params,
        ),
        requires_grad=False,
    )

    if load_extra_params:
        for param_name in qconfig["parameters"]:
            if param_name == "weight_scale":
                continue
            param_key = f"{prefix}{param_name}"
            value = state_dict.pop(param_key, None)
            if value is None:
                continue
            module.register_parameter(
                param_name,
                torch.nn.Parameter(value.to(device=device), requires_grad=False),
            )
            manually_loaded_keys.append(param_key)

    super_load(
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    )
    for key in manually_loaded_keys:
        if key in missing_keys:
            missing_keys.remove(key)


def patch_loader() -> None:
    if getattr(comfy_ops, _PATCH_FLAG, False):
        return

    original_loader = comfy_ops._load_quantized_module
    original_signature = inspect.signature(original_loader)

    def load_quantized_module(*args: Any, **kwargs: Any) -> Any:
        bound = original_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        state_dict: MutableMapping[str, Any] = bound.arguments["state_dict"]
        prefix: str = bound.arguments["prefix"]
        marker = state_dict.get(f"{prefix}comfy_quant")
        if marker is None:
            return original_loader(*args, **kwargs)

        layer_conf = json.loads(marker.numpy().tobytes())
        format_name = layer_conf.get("format")
        if not isinstance(format_name, str) or format_name not in _FORMAT_REGISTRATIONS:
            return original_loader(*args, **kwargs)

        _load_packed_rowwise_module(
            format_name=format_name,
            layer_conf=layer_conf,
            **bound.arguments,
        )

    comfy_ops._load_quantized_module = load_quantized_module
    setattr(comfy_ops, _PATCH_FLAG, True)


for format_name, registration in _FORMAT_REGISTRATIONS.items():
    register_layout_class(registration["layout_name"], registration["layout_cls"])
    QUANT_ALGOS[format_name] = {
        "storage_t": torch.uint8,
        "parameters": {"weight_scale"},
        "comfy_tensor_layout": registration["layout_name"],
        "quantize_input": False,
    }
patch_loader()

# This extension patches Comfy's existing loader; it adds no workflow node.
NODE_CLASS_MAPPINGS: dict[str, object] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}
