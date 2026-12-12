import io, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

class ProyectorVision(nn.Module):
    """Proyecta tensores visuales (3x32x32) en K vectores latentes continuos (0 tokens)."""

    def __init__(self, dim_huginn: int = 5280, num_latents: int = 1):
        super().__init__()
        self.dim_huginn = dim_huginn
        self.num_latents = num_latents
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, num_latents * dim_huginn),
        )

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        out = self.net(img_tensor)
        if self.num_latents == 1:
            return out
        return out.view(img_tensor.size(0), self.num_latents, self.dim_huginn)

class AdaptadorVision:
    """Inyecta imágenes o capturas de pantalla directo en el núcleo recurrente ONP-v1."""

    def __init__(self, motor, num_latents: int = 1):
        self.motor = motor
        self.device = motor.device
        self.num_latents = num_latents
        self.proyector = ProyectorVision(dim_huginn=5280, num_latents=num_latents).to(self.device).eval()

    @staticmethod
    def imagen_a_tensor(origen: str | Path | bytes) -> torch.Tensor:
        img = Image.open(io.BytesIO(origen)) if isinstance(origen, bytes) else Image.open(origen)
        img = img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).to(torch.float32).view(32, 32, 3).permute(2, 0, 1) / 255.0
        return arr.unsqueeze(0)

    @torch.no_grad()
    def codificar_imagen(self, origen: str | Path | bytes, num_steps: int = 12) -> dict:
        x = self.imagen_a_tensor(origen).to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        emb = self.proyector(x).to(dtype=next(self.motor.model.parameters()).dtype)
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)
        seq_len = emb.size(1)
        dummy_ids = torch.zeros((1, seq_len), dtype=torch.long, device=self.device)
        out = self.motor.model(input_ids=dummy_ids, input_embeds=emb, num_steps=num_steps)
        h = out.latent_states.float()
        vec = F.normalize(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0), dim=-1)

        if self.device == "cuda":
            torch.cuda.synchronize()
        return {
            "vector": vec,
            "latencia_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "bucles": num_steps,
            "tokens_generados": 0,
            "latents_inyectados": seq_len,
            "modalidad": "vision",
        }
