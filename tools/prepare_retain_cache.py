import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare retain cache for DACE training.")
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"))
    parser.add_argument("--output_path", type=str, default=str(ROOT_DIR / "assets" / "retain_cache.pt"))
    parser.add_argument("--coco_path", type=str, default=str(ROOT_DIR / "prompts" / "coco_30k.csv"))
    parser.add_argument("--num_prompts", type=int, default=300)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32", "bf16"])
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--samples_per_prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    return torch.float32


def load_coco_prompts(csv_path: str, num_prompts: int, seed: int) -> list[str]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"COCO prompts file not found at {csv_path}")
    df = pd.read_csv(csv_path)
    if "prompt" not in df.columns:
        raise KeyError(f"'prompt' column not found in {csv_path}")
    prompts = df["prompt"].dropna().astype(str)
    if num_prompts <= 0 or num_prompts >= len(prompts):
        return prompts.tolist()
    return prompts.sample(n=num_prompts, random_state=seed).tolist()


def encode_prompt(pipe, prompt: str, device: str) -> torch.Tensor:
    text_input = pipe.tokenizer(
        [prompt],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_encoder_device = next(pipe.text_encoder.parameters()).device
    text_embeddings = pipe.text_encoder(text_input.input_ids.to(text_encoder_device))[0]
    return text_embeddings.to(device)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    prompt_pool = load_coco_prompts(args.coco_path, args.num_prompts, args.seed)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    torch_dtype = resolve_dtype(args.dtype)
    if device == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, safety_checker=None, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DDIMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe.unet.eval()
    pipe.unet.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    if device.startswith("cuda"):
        pipe.vae.to("cpu")
        torch.cuda.empty_cache()

    lat_h = args.height // pipe.vae_scale_factor
    lat_w = args.width // pipe.vae_scale_factor
    total_items = len(prompt_pool) * max(1, args.samples_per_prompt)
    cache_items = []

    for prompt in tqdm(prompt_pool, desc="Preparing retain cache"):
        for _ in range(max(1, args.samples_per_prompt)):
            with torch.no_grad():
                prompt_embeds = encode_prompt(pipe, prompt, device).to(device=device, dtype=pipe.unet.dtype)
                timestep = torch.randint(
                    0,
                    pipe.scheduler.config.num_train_timesteps,
                    (1,),
                    device=device,
                ).long()
                latents = torch.randn(
                    (1, pipe.unet.config.in_channels, lat_h, lat_w),
                    device=device,
                    dtype=pipe.unet.dtype,
                )
                target = pipe.unet(latents, timestep, encoder_hidden_states=prompt_embeds).sample
            cache_items.append(
                {
                    "prompt": prompt,
                    "z_t": latents.cpu(),
                    "t": timestep.cpu(),
                    "text_embeddings": prompt_embeds.cpu(),
                    "target": target.cpu(),
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    torch.save(cache_items, args.output_path)
    print(f"Saved {len(cache_items)}/{total_items} retain cache items to {args.output_path}")


if __name__ == "__main__":
    main()
