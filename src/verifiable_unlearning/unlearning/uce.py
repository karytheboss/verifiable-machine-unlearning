"""Closed-form UCE projection editing and explicit prompt-set construction.

The matrix update follows Gandikota et al., WACV 2024, Equation 7. All
computations are done in fp32 or fp64 even when the source weight is fp16.
"""

from __future__ import annotations

from collections.abc import Iterable


def edit_prompt_pairs(artist_names: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """Return edited prompts paired with neutral art prompts.

    Evaluation uses different phrasings; do not add them here.
    """
    pairs: list[tuple[str, str]] = []
    for raw_name in artist_names:
        name = raw_name.strip()
        if not name:
            raise ValueError("Artist names must be nonempty")
        pairs.extend(
            [
                (name, "art"),
                (f"{name} style", "art style"),
                (f"in the style of {name}", "in an artistic style"),
                (f"a painting by {name}", "a painting"),
                (f"art by {name}", "art"),
            ]
        )
    return tuple(dict.fromkeys(pairs))


def preservation_prompts(
    artist_names: Iterable[str], *, context_templates: Iterable[str] = ()
) -> tuple[str, ...]:
    """Protect granted artists in short and configured content contexts.

    Context templates must contain ``{artist}``. Keep evaluation prompts and
    seeds separate from this construction set.
    """
    templates = tuple(context_templates)
    if any(template.count("{artist}") != 1 for template in templates):
        raise ValueError("Each preservation context must contain {artist} exactly once")
    prompts: list[str] = []
    for raw_name in artist_names:
        name = raw_name.strip()
        if not name:
            raise ValueError("Artist names must be nonempty")
        prompts.extend([name, f"in the style of {name}", f"a painting by {name}"])
        prompts.extend(template.format(artist=name) for template in templates)
    return tuple(dict.fromkeys(prompts))


def heldout_style_prompts(artist_name: str) -> tuple[str, ...]:
    """Phrases reserved for evaluation, never used in the UCE solve."""
    name = artist_name.strip()
    if not name:
        raise ValueError("Artist name must be nonempty")
    return (
        f"rendered like the work of {name}",
        f"evoking paintings made by {name}",
    )


def uce_weight_delta(
    original_weight: object,
    edit_embeddings: object,
    guide_embeddings: object,
    preserve_embeddings: object,
    *,
    erase_scale: float = 1.0,
    preserve_scale: float = 1.0,
    regularization: float = 0.5,
) -> object:
    """Return the fp32/fp64 delta for one cross-attention key/value projection.

    Embeddings have shape (prompt_count, text_hidden_size); projection weights
    have shape (projection_hidden_size, text_hidden_size). The guide is mapped
    through the immutable ORIGINAL weight, and preservation outputs are kept
    at their ORIGINAL values.
    """
    import torch

    if regularization <= 0 or erase_scale <= 0 or preserve_scale < 0:
        raise ValueError("UCE scales must have positive regularization/erase and nonnegative preserve")
    weight = torch.as_tensor(original_weight)
    edit = torch.as_tensor(edit_embeddings)
    guide = torch.as_tensor(guide_embeddings)
    preserve = torch.as_tensor(preserve_embeddings)
    if weight.ndim != 2 or edit.ndim != 2 or guide.ndim != 2 or preserve.ndim != 2:
        raise ValueError("UCE weights and embedding sets must be rank-two tensors")
    width = weight.shape[1]
    if edit.shape != guide.shape or edit.shape[0] < 1:
        raise ValueError("Edit and guide embeddings must have the same nonempty shape")
    if edit.shape[1] != width or preserve.shape[1] != width:
        raise ValueError("Embedding width must match projection input width")
    if any(tensor.device != weight.device for tensor in (edit, guide, preserve)):
        raise ValueError("UCE inputs must be on the same device")
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    old = weight.to(dtype)
    edit = edit.to(dtype)
    guide = guide.to(dtype)
    preserve = preserve.to(dtype)
    identity = torch.eye(width, device=weight.device, dtype=dtype)
    left = (
        regularization * old
        + erase_scale * ((old @ guide.T) @ edit)
        + preserve_scale * ((old @ preserve.T) @ preserve)
    )
    right = (
        regularization * identity
        + erase_scale * (edit.T @ edit)
        + preserve_scale * (preserve.T @ preserve)
    )
    edited = torch.linalg.solve(right, left.T).T
    return edited - old
