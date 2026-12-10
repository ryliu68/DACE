import torch
import torch.nn as nn

from .embeddings import direction_from_prompt


def _apply_direction_projection(weight: torch.Tensor, direction: torch.Tensor, scale: float) -> torch.Tensor:
    unit_direction = direction / (direction.norm() + 1e-8)
    projection = (weight @ unit_direction)[:, None] * unit_direction[None, :]
    return weight - scale * projection


def apply_uce_init_svd(
    pipe,
    svd_stats,
    masks,
    uce_lamb: float = 0.6,
    uce_erase_scale: float = 1.0,
    uce_preserve_scale: float = 1.0,
    uce_preserve_concepts: list[str] | None = None,
    uce_extra_erase_concepts: list[str] | None = None,
    uce_include_proj: bool = False,
):
    del uce_preserve_scale
    del uce_preserve_concepts

    device = pipe.device
    unsafe_dirs = [component for component in svd_stats["components"].to(device)]
    if uce_extra_erase_concepts:
        for prompt in uce_extra_erase_concepts:
            unsafe_dirs.append(direction_from_prompt(pipe, prompt, device))

    touched = []
    for name, module in pipe.unet.named_modules():
        if not isinstance(module, nn.Linear) or "attn2" not in name:
            continue

        weight_name = f"{name}.weight"
        if weight_name not in masks:
            continue

        if "to_k" in name or "to_v" in name or (uce_include_proj and "to_out" in name):
            with torch.no_grad():
                weight = module.weight.data
                in_dim = int(weight.shape[1])
                local_dirs = [direction for direction in unsafe_dirs if int(direction.numel()) == in_dim]
                if not local_dirs:
                    continue
                for direction in local_dirs:
                    weight = _apply_direction_projection(weight, direction, uce_lamb * uce_erase_scale)
                module.weight.data = weight
            touched.append(weight_name)

    return touched
