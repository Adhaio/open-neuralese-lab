import os
os.environ.setdefault("HF_HOME", r"J:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID_DEFAULT = "tomg-group-umd/huginn-0125"


class PuenteNeuralese(nn.Module):
    """Decodificador ligero que traduce estados latentes de Huginn (2 * dim) a predicciones sin generar tokens."""

    def __init__(self, dim_in: int = 10560, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class MotorNeuralese:
    """Motor de pensamiento recurrente en espacio latente puro (0 tokens intermedios)."""

    def __init__(self, model_id: str = MODEL_ID_DEFAULT, device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()
        self.puente: PuenteNeuralese | None = None

    @torch.no_grad()
    def pensar_latente(self, texto: str, num_steps: int = 24) -> dict:
        """Ejecuta R vueltas en el núcleo recurrente sin emitir tokens y devuelve el vector de estado y métricas."""
        ids = self.tokenizer(texto, return_tensors="pt").to(self.device)["input_ids"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.model(ids, num_steps=num_steps)
        h = out.latent_states.float()
        vector_estado = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)

        if self.device == "cuda":
            torch.cuda.synchronize()
        latencia_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "vector": vector_estado,
            "latencia_ms": latencia_ms,
            "bucles": num_steps,
            "tokens_generados": 0,
            "norma_latente": float(torch.norm(vector_estado).item()),
        }

    @torch.no_grad()
    def pensar_adaptativo(self, texto: str, max_steps: int = 24, umbral_coseno: float = 0.985) -> dict:
        """Detiene los bucles latentes automáticamente cuando el vector interno converge."""
        ids = self.tokenizer(texto, return_tensors="pt").to(self.device)["input_ids"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        prev = None
        pasos_usados = 0
        vector_estado = None

        for s in (4, 8, 12, 16, 20, 24):
            if s > max_steps:
                break
            out = self.model(ids, num_steps=s)
            pasos_usados = s
            h = out.latent_states.float()
            vec = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)
            if prev is not None:
                cos = F.cosine_similarity(vec.unsqueeze(0), prev.unsqueeze(0), dim=-1).item()
                if cos >= umbral_coseno:
                    vector_estado = vec
                    break
            prev = vec
            vector_estado = vec

        if self.device == "cuda":
            torch.cuda.synchronize()
        latencia_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "vector": vector_estado,
            "latencia_ms": latencia_ms,
            "bucles": pasos_usados,
            "tokens_generados": 0,
        }
