# structure-tinyllm

A mini-package for token-by-token text generation with small language models (Hugging Face) that can optionally **force the output to be valid JSON matching a Pydantic model**. The constraint is applied during generation with [llguidance](https://github.com/guidance-ai/llguidance): at every step, tokens that would break the grammar are masked out, so the result can always be parsed.

## Installation

Requires Python 3.12 or later.

```bash
pip install .        # regular install
pip install -e .     # editable mode, for development
```

Dependencies: `torch`, `transformers`, `llguidance`, `pydantic>=2` and `pillow`.

## Quick start

```python
import llguidance.hf
from pydantic import BaseModel, Field
from structure_tinyllm import Generator, HFModel, get_json

class Persona(BaseModel):
    nombre: str = Field(max_length=50)
    edad: int

model = HFModel("HuggingFaceTB/SmolLM2-135M-Instruct", device="cpu")
ll_tok = llguidance.hf.from_tokenizer(model.tokenizer)
gen = Generator(model)

# Free generation: stops at EOS or after max_tokens
print(gen.generate("Once upon a time", temperature=0.2, max_tokens=50))

# JSON generation: stops when the JSON is complete
p = get_json(gen, ll_tok, "Extract the data as JSON: Ana is 31 years old.\n", Persona)
print(p)  # nombre='Ana' edad=31
```

## Image input

If the model is multimodal (a vision-language model such as `HuggingFaceTB/SmolVLM-256M-Instruct`), `HFModel` detects it from the config and loads its processor. Wrap the text and the image in an `ImagePrompt`; the image can be a path, a PIL image or a `(C, H, W)` tensor (`uint8` in 0–255 or `float` in [0, 1]):

```python
from structure_tinyllm import ImagePrompt, is_multimodal

model = HFModel("HuggingFaceTB/SmolVLM-256M-Instruct")
model.is_multimodal                      # True (is_multimodal(model_id) checks without loading weights)
ll_tok = llguidance.hf.from_tokenizer(model.tokenizer)
gen = Generator(model)

get_json(gen, ll_tok, ImagePrompt("What color is it? Answer as JSON.", "photo.jpg"), Color)
get_json(gen, ll_tok, ImagePrompt("What color is it? Answer as JSON.", tensor), Color)
```

Plain `str` prompts still work with multimodal models. Passing an `ImagePrompt` to a text-only model raises `TypeError`. The image only goes through the first forward pass (`prefill`); after that it lives in the KV cache, so the generation loop and the constraints are the same as for text.

## Layout

| Module | Contents |
|---|---|
| `protocols.py` | The `LanguageModel` and `Constraint` protocols, the two interfaces that tie everything together. |
| `generator.py` | `Generator` (the generation loop), `NoConstraint` and `sample`. |
| `hf_model.py` | `HFModel`, a `transformers` adapter that implements `LanguageModel` (text or text + image), plus `ImagePrompt`, `is_multimodal` and `load_image`. |
| `json_constraint.py` | `JsonConstraint` (JSON grammar via llguidance) and the `get_json` function. |

### `LanguageModel`

Any model that exposes:

- `eos_token_id: int`
- `encode(text) -> list[int]` and `decode(ids) -> str`
- `prefill(prompt) -> (logits, cache)`: processes the whole prompt (whatever the model accepts: a `str`, an `ImagePrompt`…) and returns the 1D logits of the last token and a fresh cache.
- `forward(ids, cache) -> (logits, cache)`: processes **only the new ids**, reuses the KV cache and returns the 1D logits of the last token.

`HFModel` is the bundled implementation, but you can write another one (llama.cpp, ONNX, a mock for tests…) without touching the generator.

### `Constraint`

- `mask(logits)`: sets the logits of disallowed tokens to `-inf`, in place.
- `consume(tok) -> list[int]`: records the chosen token and returns the tokens the grammar already forces next (*fast-forward*).
- `is_done() -> bool`: tells whether the constraint has finished.

## How the loop works

At each step, `Generator.generate`:

1. Calls `model.prefill` with the prompt on the first step, and `model.forward` with the pending tokens and the cache afterwards.
2. Applies `constraint.mask` to the logits.
3. Samples a token with `sample`: greedy if `temperature <= 0`, otherwise softmax with temperature.
4. Calls `constraint.consume`. The forced tokens it returns are appended after the sampled one, and all of them are processed in **a single** `forward` on the next step. For example, after `{"` the schema may force `nombre": "` without consulting the model.
5. Stops on EOS, when `constraint.is_done()`, or, if given, when `max_tokens` is reached.

At the end, the output is decoded in one go. This avoids breaking multibyte characters (á, ñ, emojis) that the tokenizer splits across several tokens.

## Length limits

- `generate(..., max_tokens=None)` has no limit by default. With `NoConstraint` you should pass `max_tokens`, because a small model may never emit EOS.
- `get_json` has no `max_tokens`: it waits until the JSON is complete. To keep a field from growing without bound, put the limit in the schema and llguidance turns it into part of the grammar:

```python
nombre: str = Field(max_length=50)   # at most 50 characters
edad: int = Field(ge=0, le=150)      # bounded number
```

If generation stops before the JSON is closed, `get_json` raises `RuntimeError`.

## Tests

```bash
pip install -e ".[test]"
pytest -m "not slow"   # unit tests with a fake model, a few seconds
pytest                 # also downloads SmolLM2-135M and SmolVLM-256M and runs them (minutes on CPU)
```
