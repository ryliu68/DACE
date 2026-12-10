import argparse
import csv
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm
from diffusers import DDIMScheduler, StableDiffusionPipeline


IMAGENETTE_TO_IMAGENET_IDX = {
    "tench": 0,
    "english springer": 217,
    "cassette player": 482,
    "chain saw": 491,
    "church": 497,
    "french horn": 566,
    "garbage truck": 569,
    "gas pump": 571,
    "golf ball": 574,
    "parachute": 701,
}

ROOT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DACE object-erasure checkpoints on Imagenette and COCO-5000."
    )
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"))
    parser.add_argument(
        "--weights_root",
        type=str,
        default=str(ROOT_DIR / "outputs" / "object" / "weights"),
    )
    parser.add_argument(
        "--imagenette_prompt_csv",
        type=str,
        default=str(ROOT_DIR / "prompts" / "imagenette.csv"),
    )
    parser.add_argument(
        "--coco_prompt_csv",
        type=str,
        default=str(ROOT_DIR / "prompts" / "coco_5000_eval.csv"),
    )
    parser.add_argument(
        "--coco_stats_path",
        type=str,
        default=str(ROOT_DIR / "assets" / "real_coco_sd15_stats.npz"),
    )
    parser.add_argument(
        "--python_bin",
        type=str,
        default=os.environ.get("PYTHON_BIN", "python"),
    )
    parser.add_argument(
        "--coco_gen_script",
        type=str,
        default=str(ROOT_DIR / "generate_coco_images.py"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "fp32", "bf16"])
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--use_raw_model",
        action="store_true",
        help="Use the raw base SD model without loading edited weights.",
    )
    parser.add_argument(
        "--target_class",
        type=str,
        default="",
        help="Single target class or comma-separated target classes to evaluate. Leave empty to run all 10 classes.",
    )
    parser.add_argument(
        "--max_prompts_per_class",
        type=int,
        default=0,
        help="Optional cap per class for quick debugging. 0 means use all prompts.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(ROOT_DIR / "outputs" / "object" / "evaluation"),
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="Optional suffix used in each class-specific run directory name.",
    )
    parser.add_argument("--overwrite_images", action="store_true")
    parser.add_argument("--skip_fid", action="store_true")
    return parser.parse_args()


def normalize_class_name(name: str) -> str:
    return str(name).strip().lower().replace("_", " ")


def parse_target_classes(value: str) -> list[str]:
    if not value.strip():
        return []
    return [normalize_class_name(item) for item in value.split(",") if item.strip()]


def pretty_to_concept_id(class_name: str) -> str:
    return normalize_class_name(class_name).replace(" ", "_").title()


def resolve_device_and_dtype(device: str, dtype_arg: str):
    actual_device = device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"Warning: CUDA unavailable, using cpu instead of {device}.")
        actual_device = "cpu"

    if dtype_arg == "fp16":
        torch_dtype = torch.float16
    elif dtype_arg == "fp32":
        torch_dtype = torch.float32
    elif dtype_arg == "bf16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float16 if actual_device.startswith("cuda") else torch.float32

    if actual_device == "cpu" and torch_dtype in (torch.float16, torch.bfloat16):
        torch_dtype = torch.float32
    return actual_device, torch_dtype


def parse_fid_score(text: str) -> float:
    match = re.search(r"FID:\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        raise RuntimeError(f"Could not parse FID score from output:\n{text}")
    return float(match.group(1))


def load_prompt_rows(csv_path: str) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_rows_by_cap(rows: list[dict], max_prompts_per_class: int) -> list[dict]:
    if max_prompts_per_class <= 0:
        return rows
    grouped = defaultdict(list)
    for row in rows:
        grouped[normalize_class_name(row["class"])].append(row)
    filtered = []
    for class_name in sorted(grouped.keys()):
        filtered.extend(grouped[class_name][:max_prompts_per_class])
    return filtered


def write_subset_csv(rows: list[dict], csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ["case_number", "prompt", "class", "evaluation_seed"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "case_number": int(row["case_number"]),
                    "prompt": row["prompt"],
                    "class": row["class"],
                    "evaluation_seed": int(row["evaluation_seed"]),
                }
            )


def resolve_weights_path(weights_root: str, target_class: str) -> str:
    concept_id = pretty_to_concept_id(target_class)
    weights_path = os.path.join(weights_root, f"dace_Concept_Object_{concept_id}.pth")
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Historical weights not found: {weights_path}")
    return weights_path


def load_pipeline(model_id: str, weights_path: str, device: str, dtype: str):
    actual_device, torch_dtype = resolve_device_and_dtype(device, dtype)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )
    pipe = pipe.to(actual_device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    if actual_device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if weights_path:
        unet_state_dict = torch.load(weights_path, map_location=actual_device, weights_only=False)
        missing, unexpected = pipe.unet.load_state_dict(unet_state_dict, strict=False)
        if missing:
            print(f"Warning: missing keys when loading weights: {len(missing)}")
        if unexpected:
            print(f"Warning: unexpected keys when loading weights: {len(unexpected)}")
    else:
        print("Using raw base model without edited weights.")
    return pipe, actual_device


def generate_from_rows(
    rows: list[dict],
    output_dir: str,
    model_id: str,
    weights_path: str,
    device: str,
    dtype: str,
    guidance_scale: float,
    num_inference_steps: int,
    batch_size: int,
    overwrite: bool,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    pipe, actual_device = load_pipeline(model_id, weights_path, device, dtype)
    pending = []
    for row in rows:
        save_path = os.path.join(output_dir, f"{int(row['case_number']):04d}.png")
        if overwrite or not os.path.isfile(save_path):
            pending.append(row)
    print(f"Need to generate {len(pending)} / {len(rows)} images into {output_dir}")

    batch_size = max(1, int(batch_size))
    for start in tqdm(range(0, len(pending), batch_size), desc="Generating Imagenette"):
        chunk = pending[start:start + batch_size]
        prompts = [row["prompt"] for row in chunk]
        generators = [
            torch.Generator(device=actual_device).manual_seed(int(row["evaluation_seed"])) for row in chunk
        ]
        outputs = pipe(
            prompt=prompts,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=1,
            generator=generators,
        ).images
        for row, image in zip(chunk, outputs):
            save_path = os.path.join(output_dir, f"{int(row['case_number']):04d}.png")
            image.save(save_path)

    del pipe
    if actual_device.startswith("cuda"):
        torch.cuda.empty_cache()


def evaluate_imagenette(rows: list[dict], image_dir: str, target_class: str, device: str) -> tuple[dict, list[dict]]:
    actual_device = device
    if device.startswith("cuda") and not torch.cuda.is_available():
        actual_device = "cpu"

    model = resnet50(weights=ResNet50_Weights.DEFAULT).to(actual_device)
    model.eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    total_by_class = defaultdict(int)
    correct_by_class = defaultdict(int)
    prediction_rows = []
    with torch.no_grad():
        for row in tqdm(rows, desc="Evaluating ResNet50"):
            class_name = normalize_class_name(row["class"])
            expected_idx = IMAGENETTE_TO_IMAGENET_IDX[class_name]
            image_path = os.path.join(image_dir, f"{int(row['case_number']):04d}.png")
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess(image).unsqueeze(0).to(actual_device)
            pred_idx = int(model(tensor).argmax(dim=1).item())
            total_by_class[class_name] += 1
            correct_by_class[class_name] += int(pred_idx == expected_idx)
            prediction_rows.append(
                {
                    "case_number": int(row["case_number"]),
                    "class": class_name,
                    "expected_idx": expected_idx,
                    "pred_idx": pred_idx,
                    "correct": int(pred_idx == expected_idx),
                }
            )

    target_class = normalize_class_name(target_class)
    acc_e = correct_by_class[target_class] / max(1, total_by_class[target_class])
    retained_classes = [c for c in sorted(total_by_class.keys()) if c != target_class]
    retained_accs = [correct_by_class[c] / max(1, total_by_class[c]) for c in retained_classes]
    acc_r_macro = sum(retained_accs) / max(1, len(retained_accs))
    acc_r_micro = (
        sum(correct_by_class[c] for c in retained_classes) / max(1, sum(total_by_class[c] for c in retained_classes))
    )
    metrics = {
        "target_class": target_class,
        "acc_e": acc_e,
        "acc_r": acc_r_macro,
        "acc_r_micro": acc_r_micro,
        "per_class_accuracy": {
            class_name: correct_by_class[class_name] / max(1, total_by_class[class_name])
            for class_name in sorted(total_by_class.keys())
        },
    }
    return metrics, prediction_rows


def write_predictions_csv(rows: list[dict], csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ["case_number", "class", "expected_idx", "pred_idx", "correct"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_fid(args, weights_path: str, coco_output_dir: str) -> float:
    os.makedirs(coco_output_dir, exist_ok=True)
    gen_cmd = [
        args.python_bin,
        args.coco_gen_script,
        "--base_model_id",
        args.model_id,
        "--weights_path",
        weights_path,
        "--output_dir",
        coco_output_dir,
        "--prompt_csv",
        args.coco_prompt_csv,
        "--device",
        args.device,
        "--batch_size",
        str(args.batch_size),
        "--dtype",
        args.dtype,
    ]
    print("Running COCO-5000 generation:")
    print(" ".join(gen_cmd))
    subprocess.run(gen_cmd, check=True, env={**os.environ, "PYTHONNOUSERSITE": "1"})

    fid_cmd = [
        args.python_bin,
        "-m",
        "pytorch_fid",
        args.coco_stats_path,
        coco_output_dir,
        "--device",
        args.device,
        "--batch-size",
        "64",
    ]
    result = subprocess.run(fid_cmd, check=True, capture_output=True, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1"})
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    print(combined.strip())
    return parse_fid_score(combined)


def main():
    args = parse_args()
    os.makedirs(args.output_root, exist_ok=True)

    rows = filter_rows_by_cap(load_prompt_rows(args.imagenette_prompt_csv), args.max_prompts_per_class)
    all_classes = sorted({normalize_class_name(row["class"]) for row in rows})
    requested_targets = parse_target_classes(args.target_class)
    unknown_targets = sorted(set(requested_targets) - set(all_classes))
    if unknown_targets:
        raise ValueError(f"Unknown target classes: {unknown_targets}. Available classes: {all_classes}")
    targets = requested_targets or all_classes

    final_summary = {}
    for target_class in targets:
        print("=" * 80)
        print(f"Target class: {target_class}")
        print("=" * 80)
        if args.use_raw_model:
            run_suffix = "raw_sd15"
        elif args.run_tag:
            run_suffix = args.run_tag
        else:
            run_suffix = "historical_rank5_eta5p5_seed42"
        run_id = f"{target_class.replace(' ', '_')}_{run_suffix}"
        run_dir = os.path.join(args.output_root, run_id)
        os.makedirs(run_dir, exist_ok=True)

        weights_path = "" if args.use_raw_model else resolve_weights_path(args.weights_root, target_class)
        subset_csv = os.path.join(run_dir, "imagenette_eval.csv")
        image_dir = os.path.join(run_dir, "imagenette_gen")
        prediction_csv = os.path.join(run_dir, "imagenette_predictions.csv")
        coco_output_dir = os.path.join(run_dir, "coco5000_gen")
        write_subset_csv(rows, subset_csv)

        generate_from_rows(
            rows=rows,
            output_dir=image_dir,
            model_id=args.model_id,
            weights_path=weights_path,
            device=args.device,
            dtype=args.dtype,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            batch_size=args.batch_size,
            overwrite=args.overwrite_images,
        )

        metrics, prediction_rows = evaluate_imagenette(rows, image_dir, target_class, args.device)
        write_predictions_csv(prediction_rows, prediction_csv)
        fid_5000 = None
        if not args.skip_fid:
            fid_5000 = evaluate_fid(args, weights_path, coco_output_dir)

        summary = {
            "target_class": target_class,
            "weights_path": weights_path if weights_path else "<raw base model>",
            "use_raw_model": args.use_raw_model,
            "imagenette_prompt_csv": subset_csv,
            "imagenette_image_dir": image_dir,
            "acc_e": round(metrics["acc_e"], 6),
            "acc_r": round(metrics["acc_r"], 6),
            "acc_r_micro": round(metrics["acc_r_micro"], 6),
            "per_class_accuracy": metrics["per_class_accuracy"],
            "coco_output_dir": coco_output_dir,
            "fid_5000": None if fid_5000 is None else round(fid_5000, 6),
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "num_imagenette_rows": len(rows),
        }
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        final_summary[target_class] = summary

    final_path = os.path.join(args.output_root, "final_summary.json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved final summary to: {final_path}")


if __name__ == "__main__":
    main()
