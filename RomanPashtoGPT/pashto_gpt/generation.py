"""Text generation for the character-level GPT."""

import torch

from .config import BLOCK_SIZE
from .model import GPT


@torch.inference_mode()
def generate(
    model: GPT,
    chars: list[str],
    prompt: str,
    length: int = 200,
    temperature: float = 0.8,
) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    device = next(model.parameters()).device
    stoi = {char: index for index, char in enumerate(chars)}
    ids = [stoi[char] for char in prompt.lower() if char in stoi] or [stoi.get("\n", 0)]
    ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    for _ in range(length):
        logits = model(ids_tensor[:, -BLOCK_SIZE:])[:, -1]
        probs = torch.softmax(logits / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1)
        ids_tensor = torch.cat([ids_tensor, next_id], dim=1)
    if was_training:
        model.train()

    return "".join(chars[index] for index in ids_tensor[0].tolist())
