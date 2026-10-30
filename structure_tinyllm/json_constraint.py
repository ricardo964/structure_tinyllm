import torch
import llguidance, llguidance.torch
from pydantic import BaseModel
from .generator import Generator
from .hf_model import ImagePrompt

class JsonConstraint:
    def __init__(self, ll_tok: llguidance.LLTokenizer, schema: type[BaseModel]) -> None:
        grammar = llguidance.LLMatcher.grammar_from_json_schema(schema.model_json_schema())
        self.matcher = llguidance.LLMatcher(ll_tok, grammar)
        if self.matcher.is_error():
            raise ValueError(f"invalid grammar: {self.matcher.get_error()}")
        self.bitmask = llguidance.torch.allocate_token_bitmask(1, ll_tok.vocab_size)

    def mask(self, logits: torch.Tensor) -> None:
        llguidance.torch.fill_next_token_bitmask(self.matcher, self.bitmask, 0)
        llguidance.torch.apply_token_bitmask_inplace(logits, self.bitmask.to(logits.device))

    def consume(self, tok: int) -> list[int]:
        self._consume(tok)
        if self.matcher.is_stopped():
            return []
        # tokens the grammar already forces
        ff = self.matcher.compute_ff_tokens()
        for t in ff:
            self._consume(t)
        return ff

    def is_done(self) -> bool:
        return self.matcher.is_stopped()

    def _consume(self, tok: int) -> None:
        if not self.matcher.consume_token(tok):
            raise RuntimeError(f"token {tok} rejected: {self.matcher.get_error()}")

def get_json[T: BaseModel](
    gen: Generator,
    ll_tok: llguidance.LLTokenizer,
    prompt: str | ImagePrompt,
    schema: type[T],
    temperature: float = 0.0,
) -> T:
    constraint = JsonConstraint(ll_tok, schema)
    text = gen.generate(prompt, constraint, temperature)
    if not constraint.is_done():
        raise RuntimeError(f"generation stopped before the JSON was complete: {text!r}")
    return schema.model_validate_json(text)
