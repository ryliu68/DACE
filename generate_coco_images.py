import argparse
import csv
import os
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parent

def resolve_torch_dtype(device, dtype_arg):
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "bf16":
        return torch.bfloat16
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.float16
    return torch.float32

def generate_coco_evaluation_images(args):
    prompt_file = args.prompt_csv
    
    if not os.path.exists(prompt_file):
        print(f"Error: {prompt_file} not found. Please pass a valid --prompt_csv (e.g., prompts/coco_5000_eval.csv).")
        return
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    torch_dtype = resolve_torch_dtype(args.device, args.dtype)
    print(f"Loading Base Model: {args.base_model_id} on {args.device} with dtype={torch_dtype}...")
    
    actual_device = args.device
    if actual_device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable, falling back to cpu from {actual_device}.")
        actual_device = "cpu"

    pipe = StableDiffusionPipeline.from_pretrained(args.base_model_id, torch_dtype=torch_dtype, safety_checker=None)
    pipe = pipe.to(actual_device)
    pipe.set_progress_bar_config(disable=True)
    
    # Use DDIM scheduler for faster inference like in training/other scripts
    from diffusers import DDIMScheduler
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    
    # Enable xformers memory efficient attention if available
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("Enabled xformers memory efficient attention.")
    except Exception as e:
        print(f"xformers not available: {e}")
        
    if actual_device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    if args.weights_path and os.path.exists(args.weights_path):
        print(f"Loading custom weights from {args.weights_path}...")
        if args.weights_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            unet_state_dict = load_file(args.weights_path)
        else:
            unet_state_dict = torch.load(args.weights_path, map_location=actual_device, weights_only=False)
        pipe.unet.load_state_dict(unet_state_dict, strict=False)
    else:
        if args.weights_path:
            print(f"Warning: weights_path {args.weights_path} specified but not found. Using raw base model.")
        else:
            print("No custom weights specified. Generating REFERENCE images using pure SD 1.5.")

    prompts = []
    with open(prompt_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompts.append({
                "case_number": int(row['case_number']),
                "prompt": row['prompt'],
                "seed": int(row['evaluation_seed'])
            })
            
    print(f"Generating {len(prompts)} images to {args.output_dir} with batch_size={args.batch_size}...")
    
    batch_size = max(1, args.batch_size)
    for start in tqdm(range(0, len(prompts), batch_size), desc="Generating COCO"):
        chunk = prompts[start:start + batch_size]
        batch_prompts = [item["prompt"] for item in chunk]
        
        generators = [torch.Generator(device=actual_device).manual_seed(item["seed"]) for item in chunk]
        
        with torch.no_grad():
            out = pipe(
                prompt=batch_prompts,
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=generators
            )
            images = out.images
            
        for item, img in zip(chunk, images):
            img_name = f"{item['case_number']:04d}.png"
            img.save(os.path.join(args.output_dir, img_name))
        
    print(f"Finished generating {len(prompts)} images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"))
    parser.add_argument("--weights_path", type=str, default="", help="Path to the erased unet weights. If empty, uses original model.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save generated images.")
    parser.add_argument(
        "--prompt_csv",
        type=str,
        default=str(ROOT_DIR / "prompts" / "coco_5000_eval.csv"),
        help="CSV with columns: case_number,prompt,evaluation_seed",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for generation")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["auto", "fp16", "fp32", "bf16"], help="Precision mode")
    
    args = parser.parse_args()
    generate_coco_evaluation_images(args)
