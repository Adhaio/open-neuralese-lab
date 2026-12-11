import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProyectorTelemetria(nn.Module):
    """Proyecta series temporales de sensores directamente al espacio latente de Huginn (0 tokens)."""

    def __init__(self, num_canales: int = 4, ventana: int = 16, dim_huginn: int = 5280):
        super().__init__()
        self.num_canales = num_canales
        self.ventana = ventana
        self.encoder = nn.Sequential(
            nn.Linear(num_canales * ventana, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, dim_huginn),
        )

    def forward(self, serie: torch.Tensor) -> torch.Tensor:
        # serie: [batch, ventana, num_canales] -> [batch, dim_huginn]
        plano = serie.reshape(serie.size(0), -1)
        return self.encoder(plano)

class AdaptadorTelemetria:
    """Inyecta señales físicas directamente en el núcleo recurrente de MotorNeuralese."""

    def __init__(self, motor, num_canales: int = 4, ventana: int = 16):
        self.motor = motor
        self.device = motor.device
        self.proyector = ProyectorTelemetria(num_canales, ventana, dim_huginn=5280).to(self.device)
        self.proyector.eval()

    @torch.no_grad()
    def codificar_senal(self, serie: torch.Tensor, num_steps: int = 12) -> dict:
        """Pasa la serie temporal por el núcleo recurrente de Huginn sin usar el tokenizador."""
        if serie.dim() == 2:
            serie = serie.unsqueeze(0)
        serie = serie.to(self.device).float()

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 1. Proyección directa a espacio latente (sin palabras ni tokens)
        emb = self.proyector(serie).to(dtype=next(self.motor.model.parameters()).dtype).unsqueeze(1)
        # 2. El núcleo recurrente de Huginn piensa sobre la señal física
        out = self.motor.model(input_ids=torch.zeros((emb.size(0), 1), dtype=torch.long, device=self.device), input_embeds=emb, num_steps=num_steps)
        h = out.latent_states.float()
        vec_10560 = F.normalize(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0), dim=-1)

        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        return {
            "vector": vec_10560,
            "latencia_ms": round(ms, 2),
            "bucles": num_steps,
            "tokens_generados": 0,
            "modalidad": "telemetria",
        }
