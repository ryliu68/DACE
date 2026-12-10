import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dace.selection import get_block_name, get_module_name
from dace_utils.diffuser_custom_generate import custom_sample


def compute_scores_for_prompt(model, prompt, base_prompt, start_guidance, device, ddim_steps=50):
    text_input = model.tokenizer(
        [prompt, base_prompt],
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        text_embeddings = model.text_encoder(text_input.input_ids.to(device))[0]

    layer_scores = {}
    model_weights = model.unet.state_dict()
    for t in range(1, ddim_steps + 1):
        z, timestep = custom_sample(model, [prompt], until_t=t, guidance_scale=start_guidance)
        z = model.scheduler.scale_model_input(z, t)
        z = torch.cat([z] * 2)
        noise = model.unet(z, timestep, encoder_hidden_states=text_embeddings).sample
        obj = ((noise[0] - noise[1].detach()) ** 2).sum()
        model.unet.zero_grad()
        obj.backward()

        for name, mod in model.unet.named_parameters():
            if mod.grad is None or name not in model_weights:
                continue
            block = get_block_name(name)
            module = get_module_name(name)
            if not block or not module:
                continue
            key = f"{block}.{module}"
            score = torch.abs(model_weights[name].detach().cpu().float() * mod.grad.detach().cpu().float()).flatten()
            k = max(1, int(score.numel() * 0.01))
            layer_scores.setdefault(key, []).append(torch.topk(score, k).values.mean().item())

    return {key: sum(vals) for key, vals in layer_scores.items() if vals}


def parse_args():
    parser = argparse.ArgumentParser(description="Compute CAD baseline statistics for DACE layer localization.")
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"))
    parser.add_argument("--prompt_csv", type=str, default=str(ROOT_DIR / "prompts" / "coco_30k.csv"))
    parser.add_argument("--output_path", type=str, default=str(ROOT_DIR / "assets" / "cad_standard_baseline.json"))
    parser.add_argument("--num_prompts", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_prompt", type=str, default="")
    parser.add_argument("--start_guidance", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ddim_steps", type=int, default=50)
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.prompt_csv)
    prompts = df["prompt"].dropna().astype(str)
    if args.num_prompts > 0 and args.num_prompts < len(prompts):
        prompts = prompts.sample(n=args.num_prompts, random_state=args.seed)
    prompts = prompts.tolist()

    print(f"Loading model: {args.model_id}")
    model = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=torch.float16).to(args.device)
    model.scheduler = DDIMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    model.scheduler.set_timesteps(args.ddim_steps)

    all_scores = {}
    for idx, prompt in enumerate(prompts, start=1):
        print(f"[{idx}/{len(prompts)}] Computing baseline scores for prompt: {prompt}")
        scores = compute_scores_for_prompt(
            model=model,
            prompt=prompt,
            base_prompt=args.base_prompt,
            start_guidance=args.start_guidance,
            device=args.device,
            ddim_steps=args.ddim_steps,
        )
        for key, value in scores.items():
            all_scores.setdefault(key, []).append(value)

    summary = {
        key: {
            "mean": float(sum(values) / len(values)),
            "std": float(torch.tensor(values, dtype=torch.float32).std(unbiased=False).item()) if len(values) > 1 else 0.0,
            "count": len(values),
        }
        for key, values in sorted(all_scores.items())
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved CAD baseline to {args.output_path}")


if __name__ == "__main__":
    main()
