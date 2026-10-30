from typing import Any
import pytest
import torch
from structure_tinyllm import Generator

VOCAB = 10
EOS = 0

class FakeModel:
    """Emits a fixed sequence of tokens and records every call."""

    eos_token_id = EOS

    def __init__(self, script: list[int]) -> None:
        self.script = script
        self.prefills: list[Any] = []
        self.forwards: list[list[int]] = []

    def encode(self, text: str) -> list[int]:
        return [1] * len(text)

    def decode(self, ids: list[int]) -> str:
        return ",".join(map(str, ids))

    def _logits(self) -> torch.Tensor:
        logits = torch.zeros(VOCAB)
        logits[self.script[len(self.forwards)]] = 1.0
        return logits

    def prefill(self, prompt: Any) -> tuple[torch.Tensor, Any]:
        self.prefills.append(prompt)
        return self._logits(), "cache"

    def forward(self, ids: list[int], cache: Any) -> tuple[torch.Tensor, Any]:
        assert cache == "cache"
        self.forwards.append(ids)
        return self._logits(), cache

class ForcingConstraint:
    """Forces `forced` after the first token and is done after `done_after` consumed tokens."""

    def __init__(self, forced: list[int], done_after: int) -> None:
        self.forced = forced
        self.done_after = done_after
        self.consumed: list[int] = []

    def mask(self, logits: torch.Tensor) -> None:
        pass

    def consume(self, tok: int) -> list[int]:
        self.consumed.append(tok)
        ff = self.forced if len(self.consumed) == 1 else []
        self.consumed.extend(ff)
        return ff

    def is_done(self) -> bool:
        return len(self.consumed) >= self.done_after

def test_prompt_goes_to_prefill_untouched():
    model = FakeModel([3, EOS])
    prompt = object()  # e.g. an ImagePrompt; the generator must not inspect it
    Generator(model).generate(prompt)
    assert model.prefills == [prompt]

def test_stops_at_eos_without_emitting_it():
    model = FakeModel([3, 4, EOS])
    assert Generator(model).generate("hi") == "3,4"
    assert model.forwards == [[3], [4]]

def test_max_tokens_limits_forwards():
    model = FakeModel([5] * 10)
    assert Generator(model).generate("hi", max_tokens=3) == "5,5,5"
    assert len(model.forwards) == 2  # the last sampled token is never fed back

def test_forced_tokens_are_batched_in_one_forward():
    model = FakeModel([3, 4, EOS])
    constraint = ForcingConstraint(forced=[7, 8], done_after=99)
    assert Generator(model).generate("hi", constraint) == "3,7,8,4"
    assert model.forwards[0] == [3, 7, 8]

def test_no_extra_forward_once_constraint_is_done():
    model = FakeModel([3, 4])
    constraint = ForcingConstraint(forced=[7], done_after=2)
    assert Generator(model).generate("hi", constraint) == "3,7"
    assert model.forwards == []

def test_mask_is_applied_before_sampling():
    class BanThree(ForcingConstraint):
        def mask(self, logits: torch.Tensor) -> None:
            logits[3] = float("-inf")

    model = FakeModel([3, EOS])
    out = Generator(model).generate("hi", BanThree([], 99), max_tokens=1)
    assert out != "3"
