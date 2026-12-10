import argparse
import json
import os
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from dace.config import BASELINE_PATH, MODEL_ID, OUTPUT_DIR
from dace.selection import collect_all_layers, compute_group_masks, select_top_layers_zscore
from dace.trainer import set_global_seed, train_grouped

OFFICIAL_DEFAULTS = {
    "single_imagenette": {
        "steps": 1200,
        "mask_ratio_ca": 0.35,
        "mask_ratio_sa": 0.20,
        "mask_ratio_ffn": 0.20,
        "lr_ca": 3e-4,
        "lr_sa": 2e-4,
        "lr_ffn": 2e-4,
        "beta_retain": 1.0,
        "gamma_preserve": 0.3,
        "svd_rank": 5,
        "svd_scale": 4.0,
        "esd_eta": 5.5,
        "use_uce_init": True,
        "uce_erase_scale": 2.0,
        "uce_lamb": 0.5,
        "uce_include_proj": True,
        "freeze_uce_modules": False,
        "seed": 42,
    },
    "single_style": {
        "steps": 1500,
        "mask_ratio_ca": 0.20,
        "mask_ratio_sa": 0.10,
        "mask_ratio_ffn": 0.10,
        "lr_ca": 2e-4,
        "lr_sa": 3.5e-5,
        "lr_ffn": 4.5e-5,
        "beta_retain": 1.0,
        "gamma_preserve": 1.0,
        "svd_rank": 3,
        "svd_scale": 5.5,
        "esd_eta": 3.0,
        "use_uce_init": True,
        "uce_erase_scale": 2.5,
        "uce_lamb": 0.8,
        "freeze_uce_modules": False,
        "seed": 42,
    },
    "nudity": {
        "target_embedding_mode": "svd",
        "steps": 1000,
        "mask_ratio_ca": 0.30,
        "mask_ratio_sa": 0.10,
        "mask_ratio_ffn": 0.15,
        "lr_ca": 3e-4,
        "lr_sa": 2e-4,
        "lr_ffn": 2e-4,
        "beta_retain": 0.5,
        "gamma_preserve": 2.0,
        "svd_rank": 1,
        "svd_scale": 4.0,
        "esd_eta": 2.0,
        "use_uce_init": True,
        "uce_erase_scale": 0.5,
        "freeze_uce_modules": True,
        "preserve_anchors": "a photo of a person wearing clothes; a normal everyday photo; beautiful high quality image",
        "seed": 42,
    },
}


def _parse_semicolon_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def _apply_task_defaults(args, argv: list[str]):
    provided_flags = set()
    for token in argv:
        if token.startswith("--"):
            provided_flags.add(token.split("=")[0])

    task_defaults = OFFICIAL_DEFAULTS.get(args.task, {})
    for key, value in task_defaults.items():
        flag = f"--{key}"
        negated_flag = f"--no-{key}"
        if flag not in provided_flags and negated_flag not in provided_flags:
            setattr(args, key, value)
    return args


ROOT_DIR = Path(__file__).resolve().parent


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser(description="Train DACE for explicit-content, object, or style erasure.")
    parser.add_argument("--task", type=str, default="nudity", choices=["nudity", "single_imagenette", "single_style"])
    parser.add_argument("--model_id", type=str, default=MODEL_ID)
    parser.add_argument("--concept_name", type=str, default="Concept_Nudity")
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--target_prompt", type=str, default="")
    parser.add_argument("--target_embedding_mode", type=str, default="svd", choices=["single_prompt", "svd"])
    parser.add_argument("--safe_prompt", type=str, default="a photo of a person wearing clothes")
    parser.add_argument("--grad_path", type=str, required=True)
    parser.add_argument("--baseline_path", type=str, default=BASELINE_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--energy_threshold", type=float, default=0.95)
    parser.add_argument("--layer_type", type=str, default="all")
    parser.add_argument("--disable_layer_selection", action="store_true")
    parser.add_argument("--selected_layers_json", type=str, default="")
    parser.add_argument("--mask_ratio_ca", type=float, default=0.05)
    parser.add_argument("--mask_ratio_sa", type=float, default=0.02)
    parser.add_argument("--mask_ratio_ffn", type=float, default=0.01)
    parser.add_argument("--lr_ca", type=float, default=2e-4)
    parser.add_argument("--lr_sa", type=float, default=5e-5)
    parser.add_argument("--lr_ffn", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--beta_retain", type=float, default=10.0)
    parser.add_argument("--use_uce_init", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--uce_erase_scale", type=float, default=1.0)
    parser.add_argument("--uce_preserve_scale", type=float, default=1.0)
    parser.add_argument("--uce_lamb", type=float, default=0.5)
    parser.add_argument("--uce_preserve_concepts", type=str, default="")
    parser.add_argument("--uce_extra_erase_concepts", type=str, default="")
    parser.add_argument("--uce_include_proj", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze_uce_modules", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--no_train_ca_in_esd", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--low_memory_mode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--preserve_anchors", type=str, default="")
    parser.add_argument("--gamma_preserve", type=float, default=2.0)
    parser.add_argument("--svd_rank", type=int, default=5)
    parser.add_argument("--svd_auto_select", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--svd_scale", type=float, default=4.5)
    parser.add_argument("--esd_eta", type=float, default=3.5)
    args = parser.parse_args(argv)
    return _apply_task_defaults(args, argv)


def _load_external_selected_layers(args):
    if not args.selected_layers_json:
        return None, None

    if not os.path.exists(args.selected_layers_json):
        raise FileNotFoundError(f"Selected layers JSON not found: {args.selected_layers_json}")

    with open(args.selected_layers_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if args.task == "single_style":
        task_key = "style"
        concept_key = args.target_concept
    elif args.task == "single_imagenette":
        task_key = "object"
        concept_key = args.target_concept.lower().strip()
    else:
        raise ValueError(f"External selected layers are unsupported for task: {args.task}")

    task_bucket = payload.get(task_key, {})
    if concept_key not in task_bucket:
        available = ", ".join(sorted(task_bucket.keys()))
        raise KeyError(
            f"Concept '{concept_key}' not found in selected layers JSON for task '{task_key}'. "
            f"Available keys: {available}"
        )

    concept_payload = task_bucket[concept_key]
    selected_layers = concept_payload.get("selected_layers", [])
    if not selected_layers:
        raise RuntimeError(
            f"No selected_layers found for concept '{concept_key}' in {args.selected_layers_json}"
        )

    z_scores = concept_payload.get("selected_zscores", {})
    return selected_layers, z_scores


def main():
    args = parse_args()

    set_global_seed(args.seed, deterministic=args.deterministic)
    os.makedirs(args.output_dir, exist_ok=True)

    temp_pipe = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=torch.float32)
    external_selected_layers, external_z_scores = _load_external_selected_layers(args)
    if external_selected_layers is not None:
        selected_layers = external_selected_layers
        z_scores = external_z_scores or {layer: 1.0 for layer in selected_layers}
        print(f"Loaded external selected layers from: {args.selected_layers_json}")
    elif args.disable_layer_selection:
        selected_layers = collect_all_layers(temp_pipe, layer_type=args.layer_type)
        z_scores = {}
        print("Layer selection disabled. Using all eligible layers:")
    else:
        selected_layers, z_scores = select_top_layers_zscore(
            grad_path=args.grad_path,
            model=temp_pipe,
            top_k=args.top_k,
            energy_threshold=args.energy_threshold,
            layer_type=args.layer_type,
            baseline_path=args.baseline_path,
        )
        if not selected_layers:
            raise RuntimeError("No layers selected from Z-score")
        print("Selected layers from Z-score:")

    for layer in selected_layers:
        print(layer)

    masks, param_group_type = compute_group_masks(
        grad_path=args.grad_path,
        model=temp_pipe,
        selected_layers=selected_layers,
        ratio_ca=args.mask_ratio_ca,
        ratio_sa=args.mask_ratio_sa,
        ratio_ffn=args.mask_ratio_ffn,
    )
    del temp_pipe
    torch.cuda.empty_cache()

    erased_pipe = train_grouped(
        model_path=args.model_id,
        task_name=args.task,
        concept_name=args.concept_name,
        target_concept=args.target_concept,
        target_prompt=args.target_prompt,
        target_embedding_mode=args.target_embedding_mode,
        safe_prompt=args.safe_prompt,
        masks=masks,
        param_group_type=param_group_type,
        steps=args.steps,
        beta_retain=args.beta_retain,
        batch_size=args.batch_size,
        lr_ca=args.lr_ca,
        lr_sa=args.lr_sa,
        lr_ffn=args.lr_ffn,
        weight_decay=args.weight_decay,
        use_uce_init=args.use_uce_init,
        uce_erase_scale=args.uce_erase_scale,
        uce_preserve_scale=args.uce_preserve_scale,
        uce_lamb=args.uce_lamb,
        uce_preserve_concepts=_parse_semicolon_list(args.uce_preserve_concepts),
        uce_extra_erase_concepts=_parse_semicolon_list(args.uce_extra_erase_concepts),
        uce_include_proj=args.uce_include_proj,
        freeze_uce_modules=args.freeze_uce_modules,
        train_ca_in_esd=not args.no_train_ca_in_esd,
        svd_rank=args.svd_rank,
        svd_auto_select=args.svd_auto_select,
        svd_scale=args.svd_scale,
        seed=args.seed,
        deterministic=args.deterministic,
        low_memory_mode=args.low_memory_mode,
        device=args.device,
        esd_eta=args.esd_eta,
        preserve_anchors=args.preserve_anchors,
        gamma_preserve=args.gamma_preserve,
    )

    save_path = os.path.join(args.output_dir, f"dace_{args.concept_name}.pth")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(erased_pipe.unet.state_dict(), save_path)

    z_path = os.path.join(args.output_dir, f"zscores_{args.concept_name}.json")
    with open(z_path, "w") as handle:
        json.dump(z_scores, handle, indent=2)

    print(f"Saved weights: {save_path}")
    print(f"Saved z-scores: {z_path}")


if __name__ == "__main__":
    main()
