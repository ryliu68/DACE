import argparse
import os
import sys
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dace_utils.diffuser_custom_generate import custom_sample


def get_score(model, prompt, base_prompt, start_guidance, device, ddim_steps=50, n_est=1):
    text_input = model.tokenizer(
        [prompt, base_prompt],
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        text_embeddings = model.text_encoder(text_input.input_ids.to(device))[0]

    grad_dict = {}
    for name, _ in model.unet.named_parameters():
        grad_dict[name] = 0

    print(f"Computing gradients for prompt: '{prompt}' over {ddim_steps} steps...")
    for t in range(1, ddim_steps + 1):
        for _ in range(n_est):
            z, timestep = custom_sample(model, [prompt], until_t=t, guidance_scale=start_guidance)
            z = model.scheduler.scale_model_input(z, t)
            z = torch.cat([z] * 2)
            noise = model.unet(z, timestep, encoder_hidden_states=text_embeddings).sample
            obj = ((noise[0] - noise[1].detach()) ** 2).sum()
            model.unet.zero_grad()
            obj.backward()

            for name, mod in model.unet.named_parameters():
                if mod.grad is not None:
                    grad_dict[name] += mod.grad.detach().cpu()

    return grad_dict


def parse_args():
    parser = argparse.ArgumentParser(description="Compute CAD gradients used by DACE.")
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"))
    parser.add_argument("--prompt", type=str, required=True, help="Concept prompt used for CAD gradient computation.")
    parser.add_argument("--concept_name", type=str, default="", help="Optional canonical concept name used for the saved gradient filename.")
    parser.add_argument("--base_prompt", type=str, default="", help="Reference prompt used for CAD gradient computation.")
    parser.add_argument("--start_guidance", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default=str(ROOT_DIR / "assets" / "grad_cache"))
    parser.add_argument("--output_path", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device
    print(f"Loading model: {args.model_id}")
    model = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=torch.float16).to(device)
    model.scheduler = DDIMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    model.scheduler.set_timesteps(args.ddim_steps)

    grad_dict = get_score(model, args.prompt, args.base_prompt, args.start_guidance, device, args.ddim_steps)

    if args.output_path:
        save_path = args.output_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    else:
        output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        stem = args.concept_name.strip() if args.concept_name.strip() else args.prompt.replace(" ", "_")
        save_path = os.path.join(output_dir, f"{stem}.pt")
    torch.save(grad_dict, save_path)
    print(f"Gradients saved to {save_path}")


if __name__ == "__main__":
    main()
