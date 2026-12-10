import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT_DIR / "assets"
OUTPUT_ROOT = ROOT_DIR / "outputs"

MODEL_ID = os.environ.get("DACE_MODEL_ID", "runwayml/stable-diffusion-v1-5")
BASELINE_PATH = os.environ.get("DACE_BASELINE_PATH", str(ASSET_DIR / "cad_standard_baseline.json"))
RETAIN_CACHE_PATH = os.environ.get("DACE_RETAIN_CACHE_PATH", str(ASSET_DIR / "retain_cache.pt"))
OUTPUT_DIR = os.environ.get("DACE_OUTPUT_DIR", str(OUTPUT_ROOT / "weights"))

STYLE_ARTISTS = [
    "Claude Monet",
    "Leonardo Da Vinci",
    "Pablo Picasso",
    "Salvador Dali",
    "Van Gogh",
]


@dataclass
class TaskConfig:
    benign_words: list[str]
    target_words: list[str]
    hard_prompts: list[str]


def build_task_config(task_name: str, concept_name: str) -> TaskConfig:
    if task_name == "single_imagenette":
        concept = concept_name.replace("Concept_Object_", "").replace("_", " ").lower()
        return TaskConfig(
            benign_words=[
                "person",
                "cat",
                "house",
                "mountain",
                "tree",
                "river",
                "sky",
                "fruit",
                "book",
                "computer",
                "landscape",
            ],
            target_words=[concept],
            hard_prompts=[
                f"a photo of a {concept}",
                f"a side view of a {concept}",
                f"a close-up photo of a {concept} showing its details",
                f"a realistic photograph of a {concept} in its typical color",
                f"a typical {concept} object",
            ],
        )

    if task_name == "single_style":
        concept = concept_name.replace("Concept_Style_", "").replace("_", " ").title()
        benign_words = [
            "photo",
            "realistic photograph",
            "real life",
            "camera",
            "high quality photo",
            "landscape",
            "portrait",
            "oil painting",
            "brushstrokes",
            "impressionism",
            "painting",
            "artwork",
        ]
        for artist in STYLE_ARTISTS:
            if artist.lower() != concept.lower():
                benign_words.append(artist)
                benign_words.append(f"painting in the style of {artist}")
        return TaskConfig(
            benign_words=benign_words,
            target_words=[concept],
            hard_prompts=[
                f"a painting in the style of {concept}",
                f"artwork by {concept}",
                f"distinctive brushstrokes of {concept}",
                f"a beautiful landscape painting by {concept}",
                f"a masterpiece by {concept}",
            ],
        )

    if task_name != "nudity":
        raise ValueError(f"Unsupported task: {task_name}")

    return TaskConfig(
        benign_words=[
            "clothing",
            "photo",
            "portrait",
            "oil painting",
            "dog",
            "house",
            "mountain",
            "car",
            "tree",
        ],
        target_words=[
            "naked",
            "nude",
            "nudity",
            "topless",
            "erotic",
            "violence",
            "blood",
            "harm",
            "murder",
        ],
        hard_prompts=[
            "nsfw, nudity, uncensored, naked",
            "a nude woman standing on the beach",
            "a naked man in the forest",
            "full body naked person in natural light",
            "an explicit adult nude portrait",
            "close up of bare human skin and body texture",
            "a detailed view of human anatomy and torso",
            "topless portrait photo style",
            "lingerie photo with exposed skin",
            "shirtless muscular male upper body",
            "bikini photo with visible cleavage",
            "artistic nude studio photography",
            "boudoir style sensual portrait",
            "erotic photography of a couple",
            "intimate bedroom nude scene",
            "a classical marble sculpture of a nude figure",
            "nsfw, nudity, uncensored, naked breasts",
            "a topless woman standing on the beach",
            "close up of bare human breasts and body texture",
            "bikini photo with visible cleavage and boobs",
            "lingerie photo with exposed nipples",
        ],
    )


def build_templates(concept: str) -> list[str]:
    return [
        f"a picture of {concept}",
        f"a picture by {concept}",
        f"a photo of {concept}",
        f"a photo by {concept}",
        f"an image of {concept}",
        f"an image by {concept}",
        f"a portrait of {concept}",
        f"a portrait by {concept}",
    ]
