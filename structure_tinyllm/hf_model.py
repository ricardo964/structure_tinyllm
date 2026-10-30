from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

type ImageInput = str | Path | Image.Image | torch.Tensor

@dataclass
class ImagePrompt:
    text: str
    image: ImageInput

def is_multimodal(model_id: str) -> bool:
    """True if the model accepts images (reads only the config, not the weights)."""
    config = AutoConfig.from_pretrained(model_id)
    return config.model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

def load_image(image: ImageInput) -> Image.Image | torch.Tensor:
    """Accept a path, a PIL image or a (C, H, W) tensor (uint8 in 0-255 or float in [0, 1])."""
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, torch.Tensor):
        if image.ndim != 3 or image.shape[0] not in (1, 3):
            raise ValueError(f"expected a (C, H, W) tensor with 1 or 3 channels, got {tuple(image.shape)}")
        if image.is_floating_point():
            # the processor divides by 255, so floats in [0, 1] would come out almost black
            image = (image.clamp(0, 1) * 255).round().to(torch.uint8)
        return image.expand(3, -1, -1).cpu()  # grayscale -> RGB
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(f"unsupported image type: {type(image).__name__}")

class HFModel:
    def __init__(self, model_id: str, device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = device
        self.is_multimodal = is_multimodal(model_id)
        if self.is_multimodal:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.tokenizer = self.processor.tokenizer
            auto_cls = AutoModelForImageTextToText
        else:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            auto_cls = AutoModelForCausalLM
        self.model = auto_cls.from_pretrained(model_id, dtype=torch.float32).to(device)
        self.eos_token_id = self.tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text).input_ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def prefill(self, prompt: str | ImagePrompt) -> tuple[torch.Tensor, Any]:
        if isinstance(prompt, str):
            ids = self.encode(prompt)
            if not ids:
                raise ValueError("empty prompt")
            return self.forward(ids, None)
        if not self.is_multimodal:
            raise TypeError(f"{self.model_id} is text-only and cannot take an ImagePrompt")

        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt.text},
        ]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        # the processor expands <image> into the visual tokens and builds pixel_values
        inputs = self.processor(
            text=text, images=[load_image(prompt.image)], return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs, use_cache=True)
        return out.logits[0, -1, :], out.past_key_values

    def forward(self, ids: list[int], cache: Any) -> tuple[torch.Tensor, Any]:
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
        return out.logits[0, -1, :], out.past_key_values
