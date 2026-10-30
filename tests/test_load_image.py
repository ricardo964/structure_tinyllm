import pytest
import torch
from PIL import Image
from structure_tinyllm import load_image

def test_path(tmp_path):
    path = tmp_path / "red.png"
    Image.new("L", (4, 4), 128).save(path)
    for p in (path, str(path)):
        img = load_image(p)
        assert isinstance(img, Image.Image) and img.mode == "RGB"

def test_pil_is_converted_to_rgb():
    assert load_image(Image.new("RGBA", (4, 4))).mode == "RGB"

def test_uint8_tensor_is_kept():
    t = torch.randint(0, 256, (3, 4, 5), dtype=torch.uint8)
    assert torch.equal(load_image(t), t)

def test_float_tensor_is_scaled_to_uint8():
    t = torch.tensor([0.0, 0.5, 1.0, 2.0]).view(1, 1, 4).expand(3, 1, 4)
    out = load_image(t)
    assert out.dtype == torch.uint8
    assert out[0, 0].tolist() == [0, 128, 255, 255]

def test_grayscale_tensor_becomes_rgb():
    out = load_image(torch.zeros(1, 4, 4, dtype=torch.uint8))
    assert out.shape == (3, 4, 4)

@pytest.mark.parametrize("shape", [(4, 4), (4, 4, 3), (2, 4, 4), (1, 3, 4, 4)])
def test_bad_tensor_shape(shape):
    with pytest.raises(ValueError, match="C, H, W"):
        load_image(torch.zeros(shape))

def test_bad_type():
    with pytest.raises(TypeError):
        load_image(123)
