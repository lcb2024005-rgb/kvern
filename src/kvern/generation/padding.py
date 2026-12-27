import torch

FILLER_ID = 0  # Any valid id works: the mask hides it.


def pad_left(prompts: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stack prompts into one tensor. The mask is 1 for real tokens and 0 for padding.

    Padding goes on the left so that every row ends with its newest token. The next logits
    are then in the last column for all rows. The mask is None when nothing was padded.
    """
    width = max(len(prompt) for prompt in prompts)
    tokens = torch.tensor([[FILLER_ID] * (width - len(p)) + p for p in prompts])
    if all(len(prompt) == width for prompt in prompts):
        return tokens, None
    return tokens, torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])


def position_ids(mask: torch.Tensor) -> torch.Tensor:
    """Number the real tokens 0, 1, 2, ... in each row, as if there were no padding.

    Rotary attention depends only on the distance between tokens, so shifting a whole row
    would give the same result apart from rounding. True positions avoid that rounding
    difference, and models with absolute positions need them.
    """
    return (mask.cumsum(dim=1) - 1).clamp(min=0)
