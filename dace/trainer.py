import copy
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import RETAIN_CACHE_PATH, build_task_config
from .svd import build_svd_stats, get_fixed_svd_embedding
from .uce import apply_uce_init_svd


def set_global_seed(seed: int | None, deterministic: bool = False):
    if seed is not None:
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except Exception:
            pass


class RetainDataset(Dataset):
    def __init__(self, cache_path: str):
        self.data = torch.load(cache_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def build_optimizer(
    pipe,
    masks,
    param_group_type,
    lr_ca: float,
    lr_sa: float,
    lr_ffn: float,
    weight_decay: float,
    frozen_param_names: set[str] | None = None,
    train_ca_in_esd: bool = True,
):
    frozen_param_names = frozen_param_names or set()
    params_ca = []
    params_sa = []
    params_ffn = []

    for name, param in pipe.unet.named_parameters():
        if name in frozen_param_names or name not in masks:
            param.requires_grad = False
            continue
        group = param_group_type.get(name)
        if group == "ca":
            if not train_ca_in_esd:
                param.requires_grad = False
                continue
            param.requires_grad = True
            params_ca.append(param)
        elif group == "sa":
            param.requires_grad = True
            params_sa.append(param)
        elif group == "ffn":
            param.requires_grad = True
            params_ffn.append(param)
        else:
            param.requires_grad = False

    param_groups = []
    if params_ca:
        param_groups.append({"params": params_ca, "lr": lr_ca, "weight_decay": weight_decay})
    if params_sa:
        param_groups.append({"params": params_sa, "lr": lr_sa, "weight_decay": weight_decay})
    if params_ffn:
        param_groups.append({"params": params_ffn, "lr": lr_ffn, "weight_decay": weight_decay})
    if not param_groups:
        raise RuntimeError("No parameters selected for optimization")
    return torch.optim.AdamW(param_groups)


def _build_target_embedding(
    pipe,
    target_embedding_mode,
    target_prompt,
    target_concept,
    task_config,
    svd_rank,
    device,
    svd_auto_select: bool = True,
):
    if target_embedding_mode == "single_prompt":
        prompt = (target_prompt or target_concept or "").strip()
        if not prompt:
            raise ValueError("single_prompt mode requires a non-empty target_prompt or target_concept.")
        print(f"Using single-prompt erase target: {prompt}")
        with torch.no_grad():
            target_tokens = pipe.tokenizer(
                prompt,
                return_tensors="pt",
                padding="max_length",
                max_length=pipe.tokenizer.model_max_length,
                truncation=True,
            ).input_ids.to(device)
            target_emb_base = pipe.text_encoder(target_tokens)[0].detach()
        return None, target_emb_base

    if svd_rank <= 0:
        raise ValueError("svd target mode requires svd_rank > 0.")
    with torch.no_grad():
        print(f"Building SVD Subspace using {len(task_config.hard_prompts)} complex hard prompts...")
        svd_stats = build_svd_stats(pipe, task_config, device, rank=svd_rank, auto_select=svd_auto_select)
    return svd_stats, None


def train_grouped(
    model_path: str,
    task_name: str,
    concept_name: str,
    target_concept: str,
    target_prompt: str,
    target_embedding_mode: str,
    safe_prompt: str,
    masks,
    param_group_type,
    steps: int = 500,
    beta_retain: float = 10.0,
    batch_size: int = 1,
    lr_ca: float = 2e-4,
    lr_sa: float = 5e-5,
    lr_ffn: float = 2e-5,
    weight_decay: float = 0.0,
    use_uce_init: bool = True,
    uce_erase_scale: float = 1.0,
    uce_preserve_scale: float = 1.0,
    uce_lamb: float = 0.5,
    uce_preserve_concepts: list[str] | None = None,
    uce_extra_erase_concepts: list[str] | None = None,
    uce_include_proj: bool = False,
    freeze_uce_modules: bool = False,
    train_ca_in_esd: bool = True,
    svd_rank: int = 5,
    svd_auto_select: bool = True,
    svd_scale: float = 1.0,
    seed: int | None = None,
    deterministic: bool = False,
    low_memory_mode: bool = False,
    device: str = "cuda:0",
    esd_eta: float = 3.5,
    preserve_anchors: str = "",
    gamma_preserve: float = 0.0,
):
    if device.startswith("cuda"):
        try:
            _ = torch.empty(1, device=device)
        except Exception:
            if not torch.cuda.is_available():
                device = "cpu"

    set_global_seed(seed, deterministic=deterministic)
    pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float32)
    pipe.to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    if deterministic:
        try:
            pipe.disable_xformers_memory_efficient_attention()
        except Exception:
            pass
        pipe.disable_attention_slicing()
    elif low_memory_mode:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("Enabled xformers memory efficient attention.")
        except Exception as exc:
            print(f"xformers not available: {exc}")
        pipe.enable_attention_slicing()
        pipe.unet.enable_gradient_checkpointing()
        print("Enabled low-memory training mode: attention slicing + gradient checkpointing.")

    pipe.unet.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)

    task_config = build_task_config(task_name, concept_name)
    svd_stats, target_emb_base = _build_target_embedding(
        pipe=pipe,
        target_embedding_mode=target_embedding_mode,
        target_prompt=target_prompt,
        target_concept=target_concept,
        task_config=task_config,
        svd_rank=svd_rank,
        device=device,
        svd_auto_select=svd_auto_select,
    )

    touched = []
    if use_uce_init:
        if svd_stats is None:
            raise ValueError("UCE initialization requires target_embedding_mode='svd' with valid SVD stats.")
        print("Applying UCE Closed-Form Initialization using SVD PCs on selected layers...")
        touched = apply_uce_init_svd(
            pipe=pipe,
            svd_stats=svd_stats,
            masks=masks,
            uce_lamb=uce_lamb,
            uce_erase_scale=uce_erase_scale,
            uce_preserve_scale=uce_preserve_scale,
            uce_preserve_concepts=uce_preserve_concepts,
            uce_extra_erase_concepts=uce_extra_erase_concepts,
            uce_include_proj=uce_include_proj,
        )
        print(f"UCE modified {len(touched)} layers.")

    teacher_unet = copy.deepcopy(pipe.unet)
    teacher_unet.eval()
    teacher_unet.requires_grad_(False)

    frozen_param_names = set(touched) if use_uce_init and freeze_uce_modules else set()
    optimizer = build_optimizer(
        pipe=pipe,
        masks=masks,
        param_group_type=param_group_type,
        lr_ca=lr_ca,
        lr_sa=lr_sa,
        lr_ffn=lr_ffn,
        weight_decay=weight_decay,
        frozen_param_names=frozen_param_names,
        train_ca_in_esd=train_ca_in_esd,
    )

    if not os.path.exists(RETAIN_CACHE_PATH):
        raise FileNotFoundError(f"Retain cache not found: {RETAIN_CACHE_PATH}")
    retain_ds = RetainDataset(RETAIN_CACHE_PATH)

    dl_generator = None
    cuda_generator = None
    if seed is not None:
        dl_generator = torch.Generator()
        dl_generator.manual_seed(int(seed))
        cuda_generator = torch.Generator(device=device)
        cuda_generator.manual_seed(int(seed))

    retain_dl = DataLoader(
        retain_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=dl_generator,
        pin_memory=device.startswith("cuda"),
    )
    retain_iter = iter(retain_dl)
    epoch_count = 0

    with torch.no_grad():
        safe_prompt = safe_prompt or ""
        null_tokens = pipe.tokenizer(
            safe_prompt,
            return_tensors="pt",
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
        ).input_ids.to(device)
        null_emb_base = pipe.text_encoder(null_tokens)[0].detach()

    if svd_stats is not None:
        for key in ["mean_embedding", "components", "std", "position_mask"]:
            svd_stats[key] = svd_stats[key].to(device)

    masks_on_device = {name: mask.to(device) for name, mask in masks.items()}
    anchor_list = [anchor.strip() for anchor in preserve_anchors.split(";") if anchor.strip()]

    pbar = tqdm(range(steps), desc="Erasing V14 (CURE-SVD + UCE + ESD)")
    for _ in pbar:
        try:
            batch = next(retain_iter)
        except StopIteration:
            epoch_count += 1
            if seed is not None and dl_generator is not None:
                dl_generator.manual_seed(int(seed) + epoch_count)
            retain_iter = iter(retain_dl)
            batch = next(retain_iter)

        current_bs = batch["z_t"].shape[0]
        z_t_retain = batch["z_t"].to(device).detach()
        t_retain = batch["t"].to(device).detach()
        emb_retain = batch["text_embeddings"].to(device).detach()
        target_retain = batch["target"].to(device).detach()

        if t_retain.dim() > 1:
            t_retain = t_retain.squeeze()
        if t_retain.dim() == 0:
            t_retain = t_retain.unsqueeze(0)
        if emb_retain.dim() == 4 and emb_retain.shape[1] == 1:
            emb_retain = emb_retain.squeeze(1)
        if target_retain.dim() == 5:
            target_retain = target_retain.squeeze(1)
        if z_t_retain.dim() == 5:
            z_t_retain = z_t_retain.squeeze(1)

        if cuda_generator is not None:
            t_erase = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (current_bs,), generator=cuda_generator, device=device).long()
            z_t_erase = torch.randn((current_bs, 4, 64, 64), generator=cuda_generator, device=device)
        else:
            t_erase = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (current_bs,), device=device).long()
            z_t_erase = torch.randn((current_bs, 4, 64, 64), device=device)

        if target_embedding_mode == "single_prompt":
            curr_target_emb = target_emb_base.repeat(current_bs, 1, 1)
        else:
            curr_target_emb = get_fixed_svd_embedding(
                stats=svd_stats,
                batch_size=current_bs,
                scale=svd_scale,
                pipe=pipe,
                extra_erase_concepts=uce_extra_erase_concepts,
            )
        curr_null_emb = null_emb_base.repeat(current_bs, 1, 1)

        with torch.no_grad():
            e_null = teacher_unet(z_t_erase, t_erase, encoder_hidden_states=curr_null_emb).sample
            e_target_raw = teacher_unet(z_t_erase, t_erase, encoder_hidden_states=curr_target_emb).sample

        e_target = e_target_raw - esd_eta * (e_target_raw - e_null)
        pred_erase = pipe.unet(z_t_erase, t_erase, encoder_hidden_states=curr_target_emb).sample
        loss_erase = F.mse_loss(pred_erase, e_target)

        pred_retain = pipe.unet(z_t_retain, t_retain, encoder_hidden_states=emb_retain).sample
        loss_retain = F.mse_loss(pred_retain, target_retain)

        preserve_loss = 0.0
        if anchor_list and gamma_preserve > 0.0:
            sampled_anchors = random.sample(anchor_list, min(2, len(anchor_list)))
            for anchor in sampled_anchors:
                anchor_tokens = pipe.tokenizer(
                    anchor,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                ).input_ids.to(device)
                anchor_embeds = pipe.text_encoder(anchor_tokens)[0].repeat(current_bs, 1, 1).detach()

                with torch.no_grad():
                    if cuda_generator is not None:
                        anchor_latents = torch.randn((current_bs, 4, 64, 64), generator=cuda_generator, device=device)
                        anchor_timesteps = torch.randint(
                            0,
                            pipe.scheduler.config.num_train_timesteps,
                            (current_bs,),
                            generator=cuda_generator,
                            device=device,
                        ).long()
                    else:
                        anchor_latents = torch.randn((current_bs, 4, 64, 64), device=device)
                        anchor_timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (current_bs,), device=device).long()
                    target_noise_anchor = teacher_unet(anchor_latents, anchor_timesteps, encoder_hidden_states=anchor_embeds).sample

                pred_noise_anchor = pipe.unet(anchor_latents, anchor_timesteps, encoder_hidden_states=anchor_embeds).sample
                preserve_loss = preserve_loss + F.mse_loss(pred_noise_anchor, target_noise_anchor)
            preserve_loss = preserve_loss / len(sampled_anchors)

        loss = loss_erase + beta_retain * loss_retain + gamma_preserve * preserve_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([param for group in optimizer.param_groups for param in group["params"]], 1.0)

        with torch.no_grad():
            for name, param in pipe.unet.named_parameters():
                if name in masks_on_device and param.grad is not None:
                    param.grad *= masks_on_device[name]

        optimizer.step()
        optimizer.zero_grad()
        pbar.set_postfix({"L_erase": float(loss_erase.item()), "L_retain": float(loss_retain.item())})

    return pipe
