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

    def __init__(self, model_id: str = MODEL_ID_DEFAULT, device: str = "cuda", auto_warmup: bool = True):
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
        if auto_warmup:
            self.warmup()

    @torch.no_grad()
    def warmup(self) -> None:
        """Precalienta kernels CUDA y operaciones vectoriales para latencia constante desde la 1a consulta."""
        dummy = self.pensar_latente("warmup signal", num_steps=4)["vector"]
        banco = F.normalize(dummy.unsqueeze(0), dim=-1)
        _ = torch.topk((banco @ banco.T).squeeze(0), k=1)
        if self.device == "cuda":
            torch.cuda.synchronize()
    @torch.no_grad()
    def pensar_latente(self, texto: str, num_steps: int = 24, solo_ultimo: bool = False) -> dict:
        """Ejecuta R vueltas en el núcleo recurrente sin emitir tokens y devuelve el vector de estado y métricas."""
        ids = self.tokenizer(texto, return_tensors="pt").to(self.device)["input_ids"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.model(ids, num_steps=num_steps)
        h = out.latent_states.float()
        if solo_ultimo:
            vector_estado = h[:, -1, :].squeeze(0)
        else:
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
    def pensar_multihop(self, consulta: str, banco_normalizado: torch.Tensor, docs_texto: list[str] | None = None, top_k: int = 2, num_steps: int = 16) -> dict:
        """Navegación asociativa de 2 saltos en espacio latente puro."""
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pasos_salto = max(6, num_steps // 2); q1 = F.normalize(self.pensar_latente(consulta, num_steps=pasos_salto)["vector"].unsqueeze(0), dim=-1)
        sim1 = (q1 @ banco_normalizado.T).squeeze(0)
        idx1 = int(torch.argmax(sim1).item())

        if docs_texto and idx1 < len(docs_texto) and top_k > 1:
            # El modelo razona qué falta tras encontrar el primer eslabón (en 8 bucles rápidos)
            contexto_salto = f"{consulta} {docs_texto[idx1]}"
            q2 = F.normalize(self.pensar_latente(contexto_salto, num_steps=pasos_salto, solo_ultimo=False)["vector"][:5280].unsqueeze(0), dim=-1)
            sim2 = (q2 @ F.normalize(banco_normalizado[:, :5280], dim=-1).T).squeeze(0)
            sim2[idx1] = -1.0  # Evita repetir el primer documento
            idx2 = int(torch.argmax(sim2).item())
            top_indices = [idx1, idx2]
            if top_k > 2:
                sim_resto = torch.maximum(sim1, sim2)
                for idx in torch.topk(sim_resto, k=min(top_k + 2, banco_normalizado.shape[0])).indices.tolist():
                    if idx not in top_indices and len(top_indices) < top_k:
                        top_indices.append(idx)
        else:
            # Fallback puramente vectorial sin re-leer texto
            q2 = F.normalize(q1 + 0.35 * banco_normalizado[idx1].unsqueeze(0), dim=-1)
            sim_total = torch.maximum(sim1, (q2 @ banco_normalizado.T).squeeze(0))
            top_indices = torch.topk(sim_total, k=min(top_k, banco_normalizado.shape[0])).indices.tolist()

        if self.device == "cuda":
            torch.cuda.synchronize()
        latencia_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "indices": top_indices,
            "latencia_ms": latencia_ms,
            "tokens_generados": 0,
        }

