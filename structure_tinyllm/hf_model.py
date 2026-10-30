from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class HFModel:
    def __init__(self, model_id: str, device: str = "cpu") -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
        ).to(device)
        self.eos_token_id = self.tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text).input_ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def forward(self, ids: list[int], cache: Any) -> tuple[torch.Tensor, Any]:
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return out.logits[0, -1, :], out.past_key_values
