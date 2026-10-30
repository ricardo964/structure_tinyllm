import itertools
import torch
from .protocols import Constraint, LanguageModel

class NoConstraint:
    """Free generation: masks nothing and never forces tokens."""

    def mask(self, logits: torch.Tensor) -> None:
        pass

    def consume(self, tok: int) -> list[int]:
        return []

    def is_done(self) -> bool:
        return False

def sample(logits: torch.Tensor, temperature: float) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probs, 1))

class Generator:
    def __init__(self, model: LanguageModel) -> None:
        self.model = model

    def generate(
        self,
        prompt: str,
        constraint: Constraint | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Generate until EOS or the constraint is done; max_tokens=None means no limit."""
        constraint = constraint or NoConstraint()
        pending = self.model.encode(prompt)
        if not pending:
            raise ValueError("empty prompt")

        cache = None
        output_ids: list[int] = []

        steps = itertools.count() if max_tokens is None else range(max_tokens)
        for _ in steps:
            if constraint.is_done():
                break

            logits, cache = self.model.forward(pending, cache)
            constraint.mask(logits)
            tok = sample(logits, temperature)
            forced = constraint.consume(tok)
            if tok == self.model.eos_token_id:
                break

            pending = [tok, *forced]  # the next forward processes them all at once
            output_ids.extend(pending)

        # decoding everything at once avoids breaking multibyte chars (á, ñ, emojis)
        return self.model.decode(output_ids)
