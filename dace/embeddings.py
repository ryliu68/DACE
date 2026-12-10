import string

import torch
import torch.nn.functional as F

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "by",
    "and",
    "or",
    "to",
    "in",
    "on",
    "with",
    "for",
    "from",
    "at",
    "as",
    "is",
    "are",
}


def get_special_token_ids(tokenizer) -> set[int]:
    return {token_id for token_id in [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id] if token_id is not None}


def build_punctuation_token_ids(tokenizer) -> set[int]:
    ids = set()
    for token, token_id in tokenizer.get_vocab().items():
        normalized = token.replace("</w>", "").replace("Ġ", "").strip()
        if normalized and all(ch in string.punctuation for ch in normalized):
            ids.add(int(token_id))
    return ids


def build_stopword_token_ids(tokenizer) -> set[int]:
    ids = set()
    for token, token_id in tokenizer.get_vocab().items():
        normalized = token.replace("</w>", "").replace("Ġ", "").strip().lower()
        if normalized in STOPWORDS:
            ids.add(int(token_id))
    return ids


def encode_word_embedding(pipe, word: str, device: str) -> torch.Tensor:
    tokens = pipe.tokenizer(word, return_tensors="pt")
    input_ids = tokens.input_ids.to(device)
    attention_mask = tokens.attention_mask.to(device)
    with torch.no_grad():
        embedding = pipe.text_encoder(input_ids)[0][0]

    valid_mask = attention_mask[0].bool()
    valid_mask[0] = False
    eos_idx = valid_mask.nonzero().max().item()
    valid_mask[eos_idx] = False

    if valid_mask.any():
        mean_embedding = embedding[valid_mask].mean(dim=0)
    else:
        mean_embedding = embedding[1]

    return F.normalize(mean_embedding.float(), p=2, dim=0)


def direction_from_prompt(pipe, prompt: str, device: str) -> torch.Tensor:
    tokens = pipe.tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
    )
    input_ids = tokens.input_ids.to(device)
    attention_mask = tokens.attention_mask.to(device)

    stopword_ids = build_stopword_token_ids(pipe.tokenizer)
    punct_ids = build_punctuation_token_ids(pipe.tokenizer)
    special_ids = get_special_token_ids(pipe.tokenizer)
    prompt_mask = torch.tensor(
        [
            1 if token.item() not in stopword_ids and token.item() not in punct_ids and token.item() not in special_ids else 0
            for token in input_ids[0]
        ],
        device=device,
        dtype=torch.bool,
    )
    if not prompt_mask.any():
        prompt_mask = attention_mask.squeeze(0).bool().clone()

    with torch.no_grad():
        embedding = pipe.text_encoder(input_ids)[0].squeeze(0)
    return embedding[prompt_mask].mean(dim=0)
