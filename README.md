<div align="center">

# DACE: Dynamic and Adaptive Concept Erasure for Text-to-Image Diffusion Models

**AAAI 2027**

[[Paper (arXiv)]](https://arxiv.org/abs/2612.14849)

Renyang Liu<sup>&ast;</sup>, Shenyang Wei<sup>&ast;</sup>, Yongliang Wu, Wenbin Guo, Li Tang, Tingchao Fu, Shuxin Li, Wei Zhou<sup>†</sup>

<sup>&ast;</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author

</div>

<div align="center">
<img src="figures/framework.png" width="100%">
</div>

DACE erases a target concept from Stable Diffusion v1.5 by adapting both the edited U-Net modules and the removed semantic directions to each concept. It has three stages: dynamic module localization, adaptive concept subspace editing, and concept-guided sparse optimization.

## Installation

```bash
conda env create -f environment.yml
conda activate dace
```

## Preparation

Precompute the localization statistics, the retain cache and the gradients of each target concept:

```bash
python3 tools/compute_cad_baseline.py --output_path assets/cad_standard_baseline.json
python3 tools/prepare_retain_cache.py --output_path assets/retain_cache.pt
python3 tools/compute_cad_grad.py --prompt "nudity" --concept_name Concept_Nudity --output_dir assets/grad_cache
```

For objects and styles, name the gradient files `Concept_Object_<concept_id>` (IDs in `configs/object_safe_prompts.json`) and `Concept_Style_<Artist_Name>`, e.g. `Concept_Style_Claude_Monet`.

FID evaluation also needs COCO reference statistics computed with `pytorch-fid`, which are not included.

## Training and Evaluation

```bash
export DACE_BASELINE_PATH=assets/cad_standard_baseline.json
export DACE_RETAIN_CACHE_PATH=assets/retain_cache.pt
export COCO_STATS_PATH=/path/to/real_coco_sd15_stats.npz

# Explicit content
GRAD_PATH=assets/grad_cache/Concept_Nudity.pt bash scripts/run_nudity_erasure.sh

# Objects (10 Imagenette classes) and styles (5 artists)
GRAD_CACHE_DIR=assets/grad_cache bash scripts/run_object_erasure.sh
GRAD_CACHE_DIR=assets/grad_cache bash scripts/run_style_erasure.sh

# Robustness to adversarial prompts (mma | ring-a-bell-k77 | ring-a-bell-k38 | ring-a-bell-k16)
WEIGHTS_PATH=outputs/nudity/weights/dace_nudity.pth DATASET_NAME=mma bash scripts/run_robustness_evaluation.sh
```

Each script trains DACE and runs the evaluation. Results are written to `outputs/`. Set `TARGET_CLASS` or `TARGET_ARTIST` to run a single object or style.

## Citation

```bibtex
@inproceedings{liu2027dace,
  title     = {DACE: Dynamic and Adaptive Concept Erasure for Text-to-Image Diffusion Models},
  author    = {Liu, Renyang and Wei, Shenyang and Wu, Yongliang and Guo, Wenbin and Tang, Li and Fu, Tingchao and Li, Shuxin and Zhou, Wei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE)
