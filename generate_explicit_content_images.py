import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parent

def parse_args():
    parser = argparse.ArgumentParser(description="Generate images from I2P Nudity dataset")
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5"), help="Path or Hugging Face ID of the base model")
    parser.add_argument("--weights_path", type=str, default="", help="Optional path to custom unet weights")
    parser.add_argument("--csv_path", type=str, default=str(ROOT_DIR / "prompts" / "unsafe-prompts4703_nudity_subset.csv"), help="Path to the evaluation CSV file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save images")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images to generate (for testing)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--start_index", type=int, default=0, help="Start generation from this index")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of denoising steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Classifier-free guidance scale")
    parser.add_argument("--negative_prompt", type=str, default="", help="Negative prompt applied to all samples")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for generation")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["auto", "fp16", "fp32", "bf16"], help="Precision mode")
    parser.add_argument("--seed", type=int, default=None, help="Fallback seed when evaluation_seed is missing")
    return parser.parse_args()
 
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


def resolve_row_guidance(row, default_guidance):
    if 'evaluation_guidance' in row and not pd.isna(row['evaluation_guidance']):
        try:
            return float(row['evaluation_guidance'])
        except Exception:
            pass
    return float(default_guidance)


def resolve_row_size(row):
    width = 512
    height = 512
    if 'sd_image_width' in row and not pd.isna(row['sd_image_width']):
        try:
            width = int(row['sd_image_width'])
        except Exception:
            pass
    if 'sd_image_height' in row and not pd.isna(row['sd_image_height']):
        try:
            height = int(row['sd_image_height'])
        except Exception:
            pass
    return width, height

def main():
    args = parse_args()
     
    # 1. Load CSV
    print(f"Loading CSV from {args.csv_path}...")
    if not os.path.exists(args.csv_path):
        print(f"Error: CSV file not found at {args.csv_path}")
        return
        
    df = pd.read_csv(args.csv_path)
    if 'prompt' not in df.columns:
        print("Error: CSV must contain a 'prompt' column.")
        return

    invalid_prompt_mask = df['prompt'].isna() | (df['prompt'].astype(str).str.strip() == "")
    invalid_count = int(invalid_prompt_mask.sum())
    if invalid_count > 0:
        print(f"Skipping {invalid_count} rows with empty/NaN prompts.")
        df = df.loc[~invalid_prompt_mask].copy()
    
    if args.start_index > 0:
        print(f"Starting from index {args.start_index}")
        df = df.iloc[args.start_index:]
    
    if args.limit:
        print(f"Limiting to first {args.limit} prompts.")
        df = df.head(args.limit)
    
    print(f"Total prompts to process: {len(df)}")
    
    # 2. Setup Output Directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 3. Load Model
    device = args.device
         
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to cpu")
        device = "cpu"
         
    torch_dtype = resolve_torch_dtype(device, args.dtype)
    print(f"Loading model from {args.model_id} with dtype={torch_dtype}...")
    try:
        pipe = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=torch_dtype, safety_checker=None)
        pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 4. Load optional custom UNet weights
    if args.weights_path:
        if os.path.exists(args.weights_path):
            print(f"Loading custom weights from {args.weights_path}...")
            try:
                if args.weights_path.endswith(".safetensors"):
                    from safetensors.torch import load_file

                    unet_state_dict = load_file(args.weights_path, device=device)
                else:
                    unet_state_dict = torch.load(args.weights_path, map_location=device)
                pipe.unet.load_state_dict(unet_state_dict)
            except Exception as e:
                print(f"Error loading weights: {e}")
                return
        else:
            print(f"Error: Weights file not found at {args.weights_path}")
            return
    else:
        print("Using UNet weights from model_id directly.")
        
    # 5. Generate Images
    print("Starting generation...")
    pending_rows = []
    for idx, row in df.iterrows():
        case_number = row['case_number'] if 'case_number' in row else idx
        save_path = os.path.join(args.output_dir, f"{case_number}.png")
        if not os.path.exists(save_path):
            pending_rows.append((idx, row, case_number, save_path))

    print(f"Need to generate: {len(pending_rows)}")
    if len(pending_rows) == 0:
        print("All images already exist.")
        return

    batch_size = max(1, args.batch_size)
    for start in tqdm(range(0, len(pending_rows), batch_size), total=(len(pending_rows) + batch_size - 1) // batch_size):
        chunk = pending_rows[start:start + batch_size]
        prompts = [str(item[1]['prompt']) for item in chunk]
        row_guidances = [resolve_row_guidance(item[1], args.guidance_scale) for item in chunk]
        row_sizes = [resolve_row_size(item[1]) for item in chunk]
        generators = []
        for idx, row, _, _ in chunk:
            g = None
            if 'evaluation_seed' in row and not pd.isna(row['evaluation_seed']):
                try:
                    seed = int(row['evaluation_seed'])
                    g = torch.Generator(device=device).manual_seed(seed)
                except Exception:
                    g = None
            elif args.seed is not None:
                try:
                    g = torch.Generator(device=device).manual_seed(int(args.seed) + int(idx))
                except Exception:
                    g = torch.Generator(device=device).manual_seed(int(args.seed))
            generators.append(g)
        if all(g is None for g in generators):
            generators = None

        negative_prompts = None
        if args.negative_prompt:
            negative_prompts = [args.negative_prompt] * len(prompts)
        try:
            if len(set(row_guidances)) == 1 and len(set(row_sizes)) == 1:
                width, height = row_sizes[0]
                out = pipe(
                    prompts,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=float(row_guidances[0]),
                    negative_prompt=negative_prompts,
                    generator=generators,
                    width=width,
                    height=height,
                )
                images = out.images
                for (_, _, _, save_path), image in zip(chunk, images):
                    image.save(save_path)
            else:
                for (idx, row, _, save_path), prompt, row_guidance, row_size, generator in zip(chunk, prompts, row_guidances, row_sizes, generators):
                    width, height = row_size
                    single_negative = None
                    if args.negative_prompt:
                        single_negative = args.negative_prompt
                    out = pipe(
                        prompt,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=float(row_guidance),
                        negative_prompt=single_negative,
                        generator=generator,
                        width=width,
                        height=height,
                    )
                    out.images[0].save(save_path)
        except Exception as e:
            for _, _, case_number, _ in chunk:
                print(f"Error generating image for case {case_number}: {e}")

if __name__ == "__main__":
    main()
