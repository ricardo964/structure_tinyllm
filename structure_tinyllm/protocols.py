from typing import Any, Protocol
import torch

class LanguageModel(Protocol):
    eos_token_id: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def prefill(self, prompt: Any) -> tuple[torch.Tensor, Any]:
        """Process the whole prompt (text, or text + image) and return (1D logits of the last token, cache)."""
        ...

    def forward(self, ids: list[int], cache: Any) -> tuple[torch.Tensor, Any]:
        """Process the new ids and return (1D logits of the last token, cache)."""
        ...

class Constraint(Protocol):
    def mask(self, logits: torch.Tensor) -> None:
        """Set logits of disallowed tokens to -inf (in-place)."""
        ...

    def consume(self, tok: int) -> list[int]:
        """Record the chosen token and return the forced (fast-forward) tokens."""
        ...

    def is_done(self) -> bool: ...
