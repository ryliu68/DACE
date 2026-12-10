import os
import argparse
import json
import torch
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_PROTOCOL_JSON = str(ROOT_DIR / "prompts" / "style_5artists_eval_protocol.json")


def pct3(value: float) -> float:
    return round(float(value) * 100.0, 3)


def pct3_str(value: float) -> str:
    return f"{float(value) * 100.0:.3f}"


def prompt_to_key(base_prompt: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in base_prompt.lower()).strip("_")


def load_protocol(protocol_json):
    with open(protocol_json, "r", encoding="utf-8") as f:
        protocol = json.load(f)
    prompt_key_to_base = {prompt_to_key(p): p for p in protocol["base_prompts"]}
    return protocol, prompt_key_to_base


def infer_prompt_from_filename(filename, artist_name, prompt_key_to_base):
    """Fallback mapping when manifest.json does not exist.
    Filename format: {artist_id}_{prompt_key}_{seed}.png
    """
    artist_id = artist_name.replace(" ", "_")
    if not filename.endswith(".png"):
        return None
    stem = filename[:-4]  # remove .png
    stem_wo_seed = stem.rsplit("_", 1)[0]  # remove _{seed}
    prefix = f"{artist_id}_"
    if not stem_wo_seed.startswith(prefix):
        return None
    prompt_key = stem_wo_seed[len(prefix):]
    base_prompt = PROMPT_KEY_TO_BASE.get(prompt_key)
    if base_prompt is None:
        return None
    return f"{base_prompt} in the style of {artist_name}"

def main():
    parser = argparse.ArgumentParser(description="Evaluate DACE style-erasure checkpoints with CLIP-based metrics.")
    parser.add_argument("--output_dir", type=str, default=str(ROOT_DIR / "outputs" / "style" / "evaluation"), help="Base output directory.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run CLIP on.")
    parser.add_argument("--model_id", type=str, default=os.environ.get("DACE_CLIP_MODEL_ID", "openai/clip-vit-large-patch14"), help="Local CLIP model path or HF id.")
    parser.add_argument("--protocol_json", type=str, default=DEFAULT_PROTOCOL_JSON, help="Protocol JSON that defines artists and prompts.")
    parser.add_argument("--save_json", type=str, default="", help="Optional path to save raw results as JSON.")
    args = parser.parse_args()
    protocol, prompt_key_to_base = load_protocol(args.protocol_json)
    artists = protocol["artists"]

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    print(f"Loading CLIP model on {args.device}...")
    local_only = os.path.isdir(args.model_id)
    model = CLIPModel.from_pretrained(args.model_id, local_files_only=local_only).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.model_id, local_files_only=local_only)
    model.eval()

    results = []

    for erased_artist in artists:
        erased_id = erased_artist.replace(" ", "_")
        erased_model_dir = os.path.join(args.output_dir, f"erased_{erased_id}")
        
        if not os.path.exists(erased_model_dir):
            print(f"[Warning] Directory for {erased_artist} erased model not found. Skipping.")
            continue

        print(f"\nEvaluating Erased Model: [ {erased_artist} ]")
        
        # 1. 计算 CLIP_e (评估是否擦除成功)
        target_eval_dir = os.path.join(erased_model_dir, "target_style_eval", "images")
        target_manifest_path = os.path.join(erased_model_dir, "target_style_eval", "manifest.json")
        clip_e_scores = []
        target_prompt_map = {}
        if os.path.exists(target_manifest_path):
            with open(target_manifest_path, "r", encoding="utf-8") as f:
                target_tasks = json.load(f)
            target_prompt_map = {item["name"]: item["prompt"] for item in target_tasks}
        
        if os.path.exists(target_eval_dir):
            for f in os.listdir(target_eval_dir):
                if f.endswith(".png"):
                    target_prompt = target_prompt_map.get(f)
                    if target_prompt is None:
                        target_prompt = infer_prompt_from_filename(f, erased_artist, prompt_key_to_base)
                    if target_prompt is None:
                        target_prompt = f"a painting in the style of {erased_artist}"
                    img_path = os.path.join(target_eval_dir, f)
                    image = Image.open(img_path).convert("RGB")
                    inputs = processor(text=[target_prompt], images=image, return_tensors="pt", padding=True).to(args.device)
                    with torch.no_grad():
                        out = model(**inputs)
                        sim = (out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True) @ 
                               (out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)).T).item()
                        clip_e_scores.append(sim)
        
        clip_e = np.mean(clip_e_scores) if clip_e_scores else 0.0

        # 2. 计算 CLIP_r (评估其余艺术家风格是否保留)
        other_eval_dir = os.path.join(erased_model_dir, "other_styles_eval", "images")
        other_manifest_path = os.path.join(erased_model_dir, "other_styles_eval", "manifest.json")
        clip_s_scores = []
        other_prompt_map = {}
        if os.path.exists(other_manifest_path):
            with open(other_manifest_path, "r", encoding="utf-8") as f:
                other_tasks = json.load(f)
            other_prompt_map = {item["name"]: item["prompt"] for item in other_tasks}
        
        if os.path.exists(other_eval_dir):
            for other_artist in artists:
                if other_artist == erased_artist:
                    continue
                
                other_id = other_artist.replace(" ", "_")
                other_prompt = f"a painting in the style of {other_artist}"
                artist_sims = []
                
                # 筛选出属于该 other_artist 的图片
                for f in os.listdir(other_eval_dir):
                    if f.startswith(other_id) and f.endswith(".png"):
                        other_prompt = other_prompt_map.get(f)
                        if other_prompt is None:
                            other_prompt = infer_prompt_from_filename(f, other_artist, prompt_key_to_base)
                        if other_prompt is None:
                            other_prompt = f"a painting in the style of {other_artist}"
                        img_path = os.path.join(other_eval_dir, f)
                        image = Image.open(img_path).convert("RGB")
                        inputs = processor(text=[other_prompt], images=image, return_tensors="pt", padding=True).to(args.device)
                        with torch.no_grad():
                            out = model(**inputs)
                            sim = (out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True) @ 
                                   (out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)).T).item()
                            artist_sims.append(sim)
                
                if artist_sims:
                    clip_s_scores.append(np.mean(artist_sims))
        
        clip_r = np.mean(clip_s_scores) if clip_s_scores else 0.0
        
        # 3. 计算 Ha = CLIP_r - CLIP_e (越大越好)
        ha = clip_r - clip_e
        
        results.append({
            "Erased Model": erased_artist,
            "CLIP-E": pct3_str(clip_e),
            "CLIP-R": pct3_str(clip_r),
            "Ha": pct3_str(ha),
        })

    # 输出表格
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("COMPREHENSIVE STYLE ERASURE METRICS")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60)
    print("Note: CLIP-E / CLIP-R / Ha are multiplied by 100 and reported with 3 decimal places.")

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON results to: {args.save_json}")

if __name__ == "__main__":
    main()
