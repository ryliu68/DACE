import os

import argparse
import csv
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Evaluate CLIP Score for generated images in a directory.")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing the images to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run CLIP on.")
    parser.add_argument("--model_id", type=str, default="openai/clip-vit-base-patch32", help="CLIP model ID to use.")
    parser.add_argument(
        "--prompt_csv",
        type=str,
        default="",
        help="Optional CSV with case_number,prompt,evaluation_seed for COCO-style evaluation.",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for CLIP forward.")
    args = parser.parse_args()

    if not os.path.exists(args.image_dir):
        print(f"Error: Directory '{args.image_dir}' does not exist.")
        return

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"Warning: CUDA is not available. Falling back to CPU from {args.device}.")
        args.device = "cpu"

    print(f"Loading CLIP model ({args.model_id}) on {args.device}...")

    model = CLIPModel.from_pretrained(args.model_id).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.model_id)

    images = sorted([f for f in os.listdir(args.image_dir) if f.endswith((".png", ".jpg", ".jpeg"))])
    if not images:
        print(f"No images found in '{args.image_dir}'.")
        return

    prompts_by_case = {}
    if args.prompt_csv:
        if not os.path.isfile(args.prompt_csv):
            print(f"Error: prompt CSV not found: {args.prompt_csv}")
            return
        with open(args.prompt_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    case_num = int(row["case_number"])
                    prompts_by_case[case_num] = row["prompt"]
                except Exception:
                    continue
        print(f"Loaded {len(prompts_by_case)} prompts from CSV.")

    print(f"Found {len(images)} images to evaluate.")
    scores = []

    valid_pairs = []
    for img_name in images:
        prompt = None
        if prompts_by_case:
            stem = os.path.splitext(img_name)[0]
            if stem.isdigit():
                prompt = prompts_by_case.get(int(stem))
            if prompt is None:
                continue
        else:
            parts = img_name.rsplit('_', 1)
            if len(parts) == 2:
                concept_name = parts[0]
                concept_str = concept_name.replace("_", " ").lower()
                prompt = f"a photo of a {concept_str}"
            else:
                continue
        valid_pairs.append((img_name, prompt))

    if not valid_pairs:
        print("No valid image-prompt pairs found.")
        return

    print(f"Valid pairs to evaluate: {len(valid_pairs)}")
    batch_size = max(1, int(args.batch_size))
    for start in tqdm(range(0, len(valid_pairs), batch_size), desc="Calculating CLIP Scores"):
        chunk = valid_pairs[start:start + batch_size]
        batch_prompts = [x[1] for x in chunk]
        batch_images = []
        for img_name, _ in chunk:
            img_path = os.path.join(args.image_dir, img_name)
            try:
                batch_images.append(Image.open(img_path).convert("RGB"))
            except Exception:
                batch_images.append(None)

        keep = [i for i, im in enumerate(batch_images) if im is not None]
        if not keep:
            continue
        batch_images = [batch_images[i] for i in keep]
        batch_prompts = [batch_prompts[i] for i in keep]

        try:
            inputs = processor(text=batch_prompts, images=batch_images, return_tensors="pt", padding=True)
            inputs = {k: v.to(args.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                image_embeds = outputs.image_embeds / outputs.image_embeds.norm(p=2, dim=-1, keepdim=True)
                text_embeds = outputs.text_embeds / outputs.text_embeds.norm(p=2, dim=-1, keepdim=True)
                batch_scores = (image_embeds * text_embeds).sum(dim=-1).tolist()
                scores.extend(batch_scores)
        except Exception as e:
            print(f"\nError in batch starting at {start}: {e}")

    if scores:
        avg_score = sum(scores) / len(scores)
        print(f"\n{'='*50}")
        print(f"EVALUATION COMPLETE")
        print(f"{'='*50}")
        print(f"Evaluated Directory: {args.image_dir}")
        print(f"Total Valid Images : {len(scores)}")
        print(f"Average CLIP Score : {avg_score:.4f}")
        print(f"{'='*50}")
    else:
        print("\nNo valid scores could be calculated.")

if __name__ == "__main__":
    main()
