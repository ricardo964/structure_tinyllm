from typing import Literal
import llguidance.hf
import pytest
import torch
from PIL import Image
from pydantic import BaseModel
from structure_tinyllm import Generator, HFModel, ImagePrompt, get_json, is_multimodal

pytestmark = pytest.mark.slow

TEXT_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
VLM_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"

class Color(BaseModel):
    color: Literal["red", "green", "blue"]

@pytest.fixture(scope="module")
def text_model() -> HFModel:
    return HFModel(TEXT_ID)

@pytest.fixture(scope="module")
def vlm() -> HFModel:
    return HFModel(VLM_ID)

def ask_color(model: HFModel, image) -> Color:
    ll_tok = llguidance.hf.from_tokenizer(model.tokenizer)
    prompt = ImagePrompt("What is the color of this image? Answer as JSON.", image)
    return get_json(Generator(model), ll_tok, prompt, Color)

def test_is_multimodal():
    assert not is_multimodal(TEXT_ID)
    assert is_multimodal(VLM_ID)

def test_text_model_rejects_images(text_model):
    assert not text_model.is_multimodal
    with pytest.raises(TypeError, match="text-only"):
        text_model.prefill(ImagePrompt("hi", Image.new("RGB", (8, 8))))

def test_text_generation_still_works(text_model):
    out = Generator(text_model).generate("The capital of France is", max_tokens=5)
    assert "Paris" in out

def test_vlm_accepts_plain_text(vlm):
    assert Generator(vlm).generate("Hello", max_tokens=3)

def test_image_from_path(vlm, tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(path)
    assert ask_color(vlm, path).color == "red"

@pytest.mark.parametrize("image", [
    torch.tensor([0, 0, 255], dtype=torch.uint8).view(3, 1, 1).expand(3, 64, 64),
    torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, 64, 64),
], ids=["uint8", "float"])
def test_image_from_tensor(vlm, image):
    assert ask_color(vlm, image).color == "blue"

def test_matches_hf_generate(vlm):
    """Our prefill + cached forward loop must reproduce transformers' greedy decoding."""
    image = Image.new("RGB", (64, 64), (0, 255, 0))
    prompt = ImagePrompt("Describe this image.", image)
    ours = Generator(vlm).generate(prompt, max_tokens=12)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt.text}]}]
    text = vlm.processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = vlm.processor(text=text, images=[image], return_tensors="pt")
    ref = vlm.model.generate(**inputs, max_new_tokens=12, do_sample=False)
    ref_text = vlm.tokenizer.decode(ref[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    assert ours == ref_text
