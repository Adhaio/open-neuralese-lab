import io, torch
from PIL import Image
from src.adapters.vision import AdaptadorVision, ProyectorVision

def test_proyector_vision_forma_y_bytes():
    proj = ProyectorVision(dim_huginn=5280).eval()
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 40, 200)).save(buf, format="PNG")
    t = AdaptadorVision.imagen_a_tensor(buf.getvalue())
    with torch.no_grad():
        out = proj(t)
    assert out.shape == (1, 5280)
    assert not torch.isnan(out).any()
