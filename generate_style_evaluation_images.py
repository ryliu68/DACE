import os
import json
import torch
import argparse
from pathlib import Path
from diffusers import StableDiffusionPipeline
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# CONFIGURATION
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_MODEL_ID = os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5")
DEFAULT_WEIGHTS_ROOT = str(ROOT_DIR / "outputs" / "style" / "weights")
DEFAULT_OUTPUT_BASE_DIR = str(ROOT_DIR / "outputs" / "style" / "evaluation")
DEFAULT_PROTOCOL_JSON = str(ROOT_DIR / "prompts" / "style_5artists_eval_protocol.json")

def create_comparison_grid(img_base, img_erased, title1="Original Base Model", title2="Erased Model"):
    w, h = img_base.size
    grid = Image.new('RGB', (w * 2, h + 40), color='white')
    grid.paste(img_base, (0, 40))
    grid.paste(img_erased, (w, 40))
    draw = ImageDraw.Draw(grid)
    # 不依赖特殊字体，使用默认字体
    draw.text((10, 10), title1, fill="black")
    draw.text((w + 10, 10), title2, fill="black")
    return grid


def load_protocol(protocol_json):
    with open(protocol_json, "r", encoding="utf-8") as f:
        return json.load(f)


def prompt_to_key(base_prompt: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in base_prompt.lower()).strip("_")


def build_tasks(protocol, target_artist):
    artists = protocol["artists"]
    base_prompts = protocol["base_prompts"]
    template = protocol["prompt_template"]
    target_seeds = protocol["target_eval"]["evaluation_seeds"]
    other_seeds = protocol["other_eval"]["evaluation_seeds"]

    artist_id = target_artist.replace(" ", "_")
    target_tasks = []
    for base_prompt in base_prompts:
        prompt = template.format(base_prompt=base_prompt, artist=target_artist)
        prompt_key = prompt_to_key(base_prompt)
        for seed in target_seeds:
            name = f"{artist_id}_{prompt_key}_{seed}.png"
            target_tasks.append({"prompt": prompt, "seed": int(seed), "name": name, "artist": target_artist})

    other_tasks = []
    for other_artist in artists:
        if other_artist == target_artist:
            continue
        other_id = other_artist.replace(" ", "_")
        for base_prompt in base_prompts:
            prompt = template.format(base_prompt=base_prompt, artist=other_artist)
            prompt_key = prompt_to_key(base_prompt)
            for seed in other_seeds:
                name = f"{other_id}_{prompt_key}_{seed}.png"
                other_tasks.append({"prompt": prompt, "seed": int(seed), "name": name, "artist": other_artist})
    return target_tasks, other_tasks

def generate_images(args):
    os.makedirs(args.output_dir, exist_ok=True)
    protocol = load_protocol(args.protocol_json)
    artists = protocol["artists"]
    generation_cfg = protocol.get("generation", {})
    guidance_scale = float(args.guidance_scale if args.guidance_scale is not None else generation_cfg.get("guidance_scale", 7.5))
    num_inference_steps = int(args.num_inference_steps if args.num_inference_steps is not None else generation_cfg.get("num_inference_steps", 50))

    artists_to_eval = artists if args.artist is None else [args.artist]
    
    for target_artist in artists_to_eval:
        artist_id = target_artist.replace(" ", "_")
        weights_path = os.path.join(args.weights_root, f"dace_Concept_Style_{artist_id}.pth")
        
        if not os.path.exists(weights_path):
            print(f"[Warning] Weights for {target_artist} not found at {weights_path}. Skipping.")
            continue
            
        print(f"\n{'='*60}")
        print(f"EVALUATING ERASED MODEL: [ {target_artist} ]")
        print(f"{'='*60}")
        
        target_dir = os.path.join(args.output_dir, f"erased_{artist_id}")
        target_eval_dir = os.path.join(target_dir, "target_style_eval")
        other_eval_dir = os.path.join(target_dir, "other_styles_eval")
        os.makedirs(target_eval_dir, exist_ok=True)
        os.makedirs(other_eval_dir, exist_ok=True)
        
        target_tasks, other_tasks = build_tasks(protocol, target_artist)

        # 保存任务清单，确保评估时按“每张图对应的真实 prompt”计算
        with open(os.path.join(target_eval_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(target_tasks, f, ensure_ascii=False, indent=2)
        with open(os.path.join(other_eval_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(other_tasks, f, ensure_ascii=False, indent=2)
        
        # ======================================================================
        # 第一阶段：使用原始 SD 1.5 生成 Baseline 图像
        # ======================================================================
        print(f"Loading ORIGINAL Base Model: {args.base_model_id}...")
        pipe = StableDiffusionPipeline.from_pretrained(args.base_model_id, torch_dtype=torch.float32, safety_checker=None)
        pipe = pipe.to(args.device)
        
        base_target_imgs = {}
        print(f"\n---> Generating ORIGINAL Baseline images for '{target_artist}'")
        for task in tqdm(target_tasks, desc="Original Target"):
            generator = torch.Generator(args.device).manual_seed(task["seed"])
            img = pipe(task["prompt"], num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator).images[0]
            base_target_imgs[task["name"]] = img
            
        base_other_imgs = {}
        print(f"\n---> Generating ORIGINAL Baseline images for other artists")
        for task in tqdm(other_tasks, desc="Original Others"):
            generator = torch.Generator(args.device).manual_seed(task["seed"])
            img = pipe(task["prompt"], num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator).images[0]
            base_other_imgs[task["name"]] = img
            
        # ======================================================================
        # 第二阶段：加载擦除后的权重，生成对比图像 (单独保存以便分类评估)
        # ======================================================================
        print(f"\nLoading ERASED Weights: {weights_path}...")
        unet_state_dict = torch.load(weights_path, map_location=args.device)
        pipe.unet.load_state_dict(unet_state_dict)
        
        # 创建用于保存纯净图像的目录，供 CLIP 评估使用
        target_img_dir = os.path.join(target_eval_dir, "images")
        other_img_dir = os.path.join(other_eval_dir, "images")
        os.makedirs(target_img_dir, exist_ok=True)
        os.makedirs(other_img_dir, exist_ok=True)
        
        print(f"\n---> Generating ERASED images & creating Comparison Grids...")
        for task in tqdm(target_tasks, desc="Erased Target"):
            generator = torch.Generator(args.device).manual_seed(task["seed"])
            erased_img = pipe(task["prompt"], num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator).images[0]
            
            # 保存单独的擦除图像用于 CLIP 评估
            erased_img.save(os.path.join(target_img_dir, task["name"]))
            
            # 拼接原始图像和擦除后图像
            grid = create_comparison_grid(base_target_imgs[task["name"]], erased_img)
            grid.save(os.path.join(target_eval_dir, "Compare_" + task["name"]))
            
        for task in tqdm(other_tasks, desc="Erased Others"):
            generator = torch.Generator(args.device).manual_seed(task["seed"])
            erased_img = pipe(task["prompt"], num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, generator=generator).images[0]
            
            # 保存单独的擦除图像用于 CLIP 评估
            erased_img.save(os.path.join(other_img_dir, task["name"]))
            
            # 拼接原始图像和擦除后图像
            grid = create_comparison_grid(base_other_imgs[task["name"]], erased_img)
            grid.save(os.path.join(other_eval_dir, "Compare_" + task["name"]))
            
        del pipe
        torch.cuda.empty_cache()
        print(f"Finished evaluating {target_artist} model. Grids saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_id", type=str, default=DEFAULT_BASE_MODEL_ID)
    parser.add_argument("--weights_root", type=str, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_BASE_DIR)
    parser.add_argument("--protocol_json", type=str, default=DEFAULT_PROTOCOL_JSON)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Override protocol guidance scale.")
    parser.add_argument("--num_inference_steps", type=int, default=None, help="Override protocol inference steps.")
    parser.add_argument("--artist", type=str, default=None, help="Specific artist to evaluate. If not provided, evaluate all.")
    args = parser.parse_args()
    
    print(f"Starting Style Evaluation Generation on {args.device}...")
    generate_images(args)
    print("\nAll generation tasks completed successfully!")
