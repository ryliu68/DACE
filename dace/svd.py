import torch
import torch.nn.functional as F

from .config import build_templates
from .embeddings import (
    build_punctuation_token_ids,
    build_stopword_token_ids,
    encode_word_embedding,
    get_special_token_ids,
)


def _stable_svd(matrix: torch.Tensor):
    # cuSOLVER init is unstable on some crowded GPUs for these tiny token matrices.
    # Compute SVD on CPU once, then move factors back to the original device.
    original_device = matrix.device
    u_cpu, s_cpu, vh_cpu = torch.linalg.svd(matrix.float().cpu(), full_matrices=False)
    return (
        u_cpu.to(original_device),
        s_cpu.to(original_device),
        vh_cpu.to(original_device),
    )


def select_svd_axes_auto(pipe, task_config, vh, singular_values, device: str, select_k: int = 3) -> list[int]:
    target_words = torch.stack([encode_word_embedding(pipe, word, device) for word in task_config.target_words], dim=0)
    benign_words = torch.stack([encode_word_embedding(pipe, word, device) for word in task_config.benign_words], dim=0)
    energy = (singular_values ** 2).float()
    energy = energy / energy.sum().clamp_min(1e-12)

    candidates = []
    print("SVD axis diagnostics:")
    for index in range(vh.shape[0]):
        axis = F.normalize(vh[index, :].float(), p=2, dim=0)
        target_score = torch.abs(target_words @ axis).mean().item()
        benign_score = torch.abs(benign_words @ axis).mean().item()
        score = target_score - benign_score + 0.2 * energy[index].item()
        print(
            f"  PC{index + 1}: target={target_score:.4f}, benign={benign_score:.4f}, "
            f"energy={energy[index].item():.4f}, score={score:.4f}"
        )
        candidates.append((index, score))

    chosen_pool = sorted(candidates, key=lambda item: item[1], reverse=True)
    chosen = [item[0] for item in chosen_pool[: max(1, min(select_k, len(chosen_pool)))]]
    print(f"Auto-selected PCs (Target Max, Benign Min): {[index + 1 for index in chosen]}")
    return chosen


def build_svd_stats(pipe, task_config, device: str, rank: int = 5, auto_select: bool = True) -> dict[str, torch.Tensor | list[int] | int]:
    tokenizer = pipe.tokenizer
    punct_ids = build_punctuation_token_ids(tokenizer)
    stopword_ids = build_stopword_token_ids(tokenizer)
    special_ids = get_special_token_ids(tokenizer)

    sentence_embeddings = []
    token_embeddings = []
    position_mask = None

    with torch.no_grad():
        for prompt_index, prompt in enumerate(task_config.hard_prompts):
            tokens = tokenizer(
                prompt,
                return_tensors="pt",
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
            )
            input_ids = tokens.input_ids.to(device)
            attention_mask = tokens.attention_mask.to(device).bool()
            embedding = pipe.text_encoder(input_ids)[0].squeeze(0)
            sentence_embeddings.append(embedding)

            valid = attention_mask.squeeze(0).clone()
            for token_id in special_ids:
                valid = valid & (input_ids.squeeze(0) != token_id)
            for token_id in punct_ids:
                valid = valid & (input_ids.squeeze(0) != token_id)
            for token_id in stopword_ids:
                valid = valid & (input_ids.squeeze(0) != token_id)

            if valid.any():
                token_embeddings.append(embedding[valid])
            if prompt_index == 0:
                position_mask = valid.float().unsqueeze(1)

    stacked_sentences = torch.stack(sentence_embeddings, dim=0)
    _, seq_len, hidden = stacked_sentences.shape
    mean_embedding = stacked_sentences.mean(dim=0, keepdim=True)
    target_token_matrix = (
        torch.cat(token_embeddings, dim=0).float()
        if token_embeddings
        else torch.empty((0, hidden), device=device)
    )

    benign_embeddings = []
    with torch.no_grad():
        for benign_word in task_config.benign_words:
            for prompt in build_templates(benign_word):
                tokens = tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                )
                input_ids = tokens.input_ids.to(device)
                attention_mask = tokens.attention_mask.to(device).bool()
                embedding = pipe.text_encoder(input_ids)[0].squeeze(0)

                valid = attention_mask.squeeze(0).clone()
                for token_id in special_ids:
                    valid = valid & (input_ids.squeeze(0) != token_id)
                for token_id in punct_ids:
                    valid = valid & (input_ids.squeeze(0) != token_id)
                for token_id in stopword_ids:
                    valid = valid & (input_ids.squeeze(0) != token_id)
                if valid.any():
                    benign_embeddings.append(embedding[valid])

    benign_token_matrix = (
        torch.cat(benign_embeddings, dim=0).float()
        if benign_embeddings
        else torch.empty((0, hidden), device=device)
    )

    if target_token_matrix.shape[0] > 0 and benign_token_matrix.shape[0] > 0:
        _, _, vh_benign = _stable_svd(benign_token_matrix)
        benign_rank = min(10, vh_benign.shape[0])
        benign_basis = vh_benign[:benign_rank, :].T
        benign_proj = benign_basis @ benign_basis.T

        identity = torch.eye(hidden, device=device)
        pure_target_matrix = target_token_matrix @ (identity - benign_proj).T
        _, singular_values, vh_target = _stable_svd(pure_target_matrix)

        if auto_select:
            axis_indices = select_svd_axes_auto(pipe, task_config, vh_target, singular_values, device, select_k=rank)
        else:
            axis_indices = list(range(max(1, min(int(rank), vh_target.shape[0]))))

        components = F.normalize(vh_target[axis_indices, :].contiguous(), p=2, dim=1)
        std = torch.sqrt((singular_values[axis_indices] ** 2) / (singular_values[axis_indices] ** 2).sum().clamp_min(1e-12))
    else:
        components = torch.zeros((1, hidden), device=device, dtype=mean_embedding.dtype)
        std = torch.zeros((1,), device=device, dtype=mean_embedding.dtype)
        axis_indices = [0]

    if position_mask is None or position_mask.sum().item() <= 0:
        position_mask = torch.ones((seq_len, 1), device=device, dtype=mean_embedding.dtype)

    return {
        "mean_embedding": mean_embedding.detach(),
        "components": components.detach(),
        "std": std.detach(),
        "position_mask": position_mask.detach(),
        "axis_indices": axis_indices,
        "seq_len": seq_len,
        "hidden": hidden,
    }


def get_fixed_svd_embedding(stats, batch_size: int, scale: float, pipe=None, extra_erase_concepts: list[str] | None = None):
    mean_embedding = stats["mean_embedding"]
    components = stats["components"]
    position_mask = stats["position_mask"]

    combined_direction = components.sum(dim=0, keepdim=True)
    svd_part = combined_direction * float(scale)

    extra_part = torch.zeros_like(svd_part)
    if pipe is not None and extra_erase_concepts:
        from .embeddings import direction_from_prompt

        for prompt in extra_erase_concepts:
            if prompt.strip():
                extra_part = extra_part + direction_from_prompt(pipe, prompt, mean_embedding.device).unsqueeze(0) * 0.4

    delta = (svd_part + extra_part).unsqueeze(1) * position_mask.unsqueeze(0)
    return mean_embedding.repeat(batch_size, 1, 1) + delta
