import json
import os

import torch

from .config import BASELINE_PATH


def get_block_name(name: str) -> str | None:
    parts = name.split(".")
    if "down_blocks" in name:
        return f"down_{parts[1]}"
    if "up_blocks" in name:
        return f"up_{parts[1]}"
    if "mid_block" in name:
        return "mid"
    return None


def get_module_name(name: str) -> str | None:
    if "attn2" in name:
        if "to_k" in name or "to_v" in name:
            return "CA-KV"
        if "to_out" in name:
            return "CA-Proj"
    if "attn1" in name:
        return "SA"
    if "ff.net" in name:
        return "FFN"
    return None


def get_layer_type_from_module(module: str | None) -> str | None:
    if module and "CA" in module:
        return "ca"
    if module == "SA":
        return "sa"
    if module == "FFN":
        return "ffn"
    return None


def _filter_layer_scores(scores: dict[str, float], layer_type: str) -> dict[str, float]:
    filtered = {}
    for key, value in scores.items():
        if layer_type == "ca" and "CA" not in key:
            continue
        if layer_type == "sa" and "SA" not in key:
            continue
        if layer_type == "ffn" and "FFN" not in key:
            continue
        if layer_type == "no_sa" and "SA" in key:
            continue
        filtered[key] = value
    return filtered


def select_top_layers_zscore(
    grad_path: str,
    model,
    top_k: int = 10,
    energy_threshold: float | None = 0.8,
    layer_type: str = "all",
    baseline_path: str = BASELINE_PATH,
):
    score_path = grad_path.replace(".pt", "_scores.json")
    if os.path.exists(score_path):
        with open(score_path, "r") as handle:
            concept_raw_scores = json.load(handle)
    else:
        grad_dict = torch.load(grad_path, map_location="cpu")
        layer_scores = {}
        model_weights = model.unet.state_dict()
        for name, grad in grad_dict.items():
            if name not in model_weights:
                continue
            block = get_block_name(name)
            module = get_module_name(name)
            if not block or not module:
                continue
            key = f"{block}.{module}"
            if key not in layer_scores:
                layer_scores[key] = []
            weight = model_weights[name].cpu().float()
            score = torch.abs(weight * grad.cpu().float()).flatten()
            k = max(1, int(score.numel() * 0.01))
            layer_scores[key].append(torch.topk(score, k).values.mean().item())
        concept_raw_scores = {
            key: sum(score_list)
            for key, score_list in layer_scores.items()
            if score_list
        }

    if not os.path.exists(baseline_path):
        raise FileNotFoundError(f"Baseline not found: {baseline_path}")
    with open(baseline_path, "r") as handle:
        baseline_stats = json.load(handle)
    baseline_filtered = {key: value for key, value in baseline_stats.items() if isinstance(value, dict)}
    concept_raw_scores = _filter_layer_scores(concept_raw_scores, layer_type)

    total_baseline_energy = sum(value["mean"] for value in baseline_filtered.values())
    total_concept_energy = sum(concept_raw_scores.values())
    z_scores = {}
    for key, concept_score in concept_raw_scores.items():
        if key not in baseline_filtered:
            continue
        baseline_mean = baseline_filtered[key]["mean"]
        baseline_std = baseline_filtered[key]["std"]
        baseline_prob = baseline_mean / total_baseline_energy
        baseline_std_norm = baseline_std / total_baseline_energy
        concept_prob = concept_score / total_concept_energy
        z_scores[key] = (concept_prob - baseline_prob) / (baseline_std_norm + 1e-9)

    sorted_layers = sorted(z_scores.items(), key=lambda item: item[1], reverse=True)
    top_layers = []
    if energy_threshold is not None:
        positive_layers = [(layer, score) for layer, score in sorted_layers if score > 0]
        sum_total = sum(score for _, score in positive_layers)
        current_sum = 0.0
        for layer, score in positive_layers:
            current_sum += score
            top_layers.append(layer)
            ratio = current_sum / sum_total if sum_total > 0 else 0.0
            if ratio >= energy_threshold:
                break
        if not top_layers and positive_layers:
            top_layers.append(positive_layers[0][0])
    else:
        top_layers = [layer for layer, _ in sorted_layers[:top_k]]

    return top_layers, z_scores


def collect_all_layers(model, layer_type: str = "all") -> list[str]:
    selected_layers = []
    seen = set()
    for name, _ in model.unet.named_parameters():
        block = get_block_name(name)
        module = get_module_name(name)
        if not block or not module:
            continue
        layer_key = f"{block}.{module}"
        if layer_type == "ca" and "CA" not in layer_key:
            continue
        if layer_type == "sa" and "SA" not in layer_key:
            continue
        if layer_type == "ffn" and "FFN" not in layer_key:
            continue
        if layer_type == "no_sa" and "SA" in layer_key:
            continue
        if layer_key not in seen:
            seen.add(layer_key)
            selected_layers.append(layer_key)
    return selected_layers


def compute_group_masks(
    grad_path: str,
    model,
    selected_layers: list[str],
    ratio_ca: float = 0.05,
    ratio_sa: float = 0.02,
    ratio_ffn: float = 0.01,
):
    grad_dict = torch.load(grad_path, map_location="cpu")
    masks = {}
    param_group_type = {}
    ratios = {"ca": ratio_ca, "sa": ratio_sa, "ffn": ratio_ffn}

    for name, param in model.unet.named_parameters():
        block = get_block_name(name)
        module = get_module_name(name)
        if not block or not module:
            continue

        layer_key = f"{block}.{module}"
        layer_type = get_layer_type_from_module(module)
        if layer_type:
            param_group_type[name] = layer_type
        if layer_key not in selected_layers or name not in grad_dict:
            continue

        ratio = ratios.get(layer_type, 0.0)
        if ratio <= 0:
            continue
        weight = param.data.cpu().float()
        grad = grad_dict[name].cpu().float()
        score = torch.abs(weight * grad)
        k = max(1, int(score.numel() * ratio))
        threshold = torch.kthvalue(score.flatten(), score.numel() - k + 1).values
        masks[name] = (score >= threshold).float()

    return masks, param_group_type
