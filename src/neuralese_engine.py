import os
os.environ.setdefault("HF_HOME", r"J:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import base64, inspect, io, math, re, subprocess, time
from collections import Counter
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID_DEFAULT = os.environ.get("NEURALESE_MODEL_ID", "Qwen/Qwen3-8B")
MEMORIA_PATH_DEFAULT = Path(__file__).resolve().parent.parent / "artifacts" / "memoria_viva.pt"

def leer_vram_real_gpu() -> tuple[float, float] | None:
    """Detecta (usada_gb, total_gb) en NVIDIA (nvidia-smi) y AMD ROCm / CUDA (mem_get_info)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8", timeout=1.5
        ).strip().splitlines()[0]
        usada_mb, total_mb = [float(x.strip()) for x in out.split(",")]
        return round(usada_mb / 1024.0, 2), round(total_mb / 1024.0, 1)
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            libre, total = torch.cuda.mem_get_info(0)
            return round((total - libre) / (1024 ** 3), 2), round(total / (1024 ** 3), 1)
    except Exception:
        pass
    return None

def detectar_perfil_hardware() -> dict:
    """Detecta VRAM libre real y salta automaticamente a RAM (CPU) si la GPU esta ocupada por otro modelo."""
    forzado = os.environ.get("NEURALESE_DEVICE", "").strip().lower()
    if forzado == "cpu" or not torch.cuda.is_available():
        return {"dispositivo": "cpu", "gpu": "CPU (Modo Co-Procesador en RAM)", "vram_gb": 0.0, "vram_libre_gb": 0.0, "perfil": "ram-coprocessor", "batch_ingesta": 4, "steps_default": 6, "dtype_banco": torch.float16}
    smi = leer_vram_real_gpu(); usada_real, vram_gb = smi if smi else (0.0, 0.0); libre_gb = round(max(0.0, vram_gb - usada_real), 1)
    if libre_gb < 7.5:
        return {"dispositivo": "cpu", "gpu": f"CPU (GPU ocupada: {libre_gb}GB libres)", "vram_gb": vram_gb, "vram_libre_gb": libre_gb, "perfil": "ram-coprocessor", "batch_ingesta": 4, "steps_default": 6, "dtype_banco": torch.float16}
    if vram_gb <= 9.0:
        perfil, batch, steps, dt_banco = "eficiente-8gb", 2, 12, torch.float16
    elif vram_gb <= 18.0:
        perfil, batch, steps, dt_banco = "equilibrado-16gb", 8, 16, torch.float16
    elif vram_gb <= 26.0:
        perfil, batch, steps, dt_banco = "alto-rendimiento-24gb", 16, 24, torch.float32
    else:
        perfil, batch, steps, dt_banco = "maximo-32gb+", 32, 32, torch.float32
    return {"dispositivo": "cuda", "gpu": torch.cuda.get_device_name(0), "vram_gb": vram_gb, "vram_libre_gb": libre_gb, "perfil": perfil, "batch_ingesta": batch, "steps_default": steps, "dtype_banco": dt_banco}

def extraer_texto_archivo(nombre: str, contenido: bytes) -> str:
    if Path(nombre).suffix.lower() == ".pdf":
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(contenido)).pages)
    return contenido.decode("utf-8", errors="ignore")

def trocear_texto(texto: str, max_chars: int = 440, solape: int = 60) -> list[str]:
    limpio = "\n".join(l.strip() for l in (texto or "").splitlines() if l.strip())
    if not limpio:
        return []
    if len(limpio) <= max_chars:
        return [limpio]
    out, ini = [], 0
    while ini < len(limpio):
        fin = min(len(limpio), ini + max_chars)
        if fin < len(limpio):
            corte = max(limpio.rfind("\n", ini, fin), limpio.rfind(". ", ini, fin))
            if corte > ini + 100:
                fin = corte + 1
        out.append(limpio[ini:fin].strip())
        if fin >= len(limpio):
            break
        ini = max(ini + 1, fin - solape)
    return [x for x in out if x]

def _puntuacion_lexica_exacta(consulta: str, docs: list[str]) -> torch.Tensor:
    tok_fn = lambda s: re.findall(r"[a-zA-Z0-9_\-\.]{2,}", s.lower())
    q_terms = set(tok_fn(consulta))
    if not q_terms or not docs:
        return torch.zeros(len(docs), dtype=torch.float32)
    doc_tokens = [tok_fn(d) for d in docs]
    n_docs = len(docs)
    df = Counter(t for toks in doc_tokens for t in set(toks))
    scores = [sum(math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) * (1.0 + math.log(Counter(toks)[t])) for t in q_terms if t in Counter(toks)) for toks in doc_tokens]
    t_scores = torch.tensor(scores, dtype=torch.float32)
    max_v = float(t_scores.max().item())
    return (t_scores / max_v) if max_v > 0 else t_scores

class PuenteNeuralese(nn.Module):
    def __init__(self, dim_in: int = 10560, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden_dim), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden_dim, 1))
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)

class MotorNeuralese:
    def __init__(
        self,
        model_id: str = MODEL_ID_DEFAULT,
        device: str | None = None,
        auto_warmup: bool = True,
        cuantizacion: str | None = None,
    ):
        self.perfil_hw = detectar_perfil_hardware()
        self.model_id = model_id
        self.device = device or self.perfil_hw["dispositivo"]
        self.cuantizacion = (cuantizacion or os.environ.get("NEURALESE_QUANTIZATION", "none")).strip().lower()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs_carga: dict = {"device_map": self.device, "trust_remote_code": True, "use_kernels": False}
        if self.device == "cuda" and self.cuantizacion in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            if self.cuantizacion == "4bit":
                kwargs_carga["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                kwargs_carga["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs_carga["dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs_carga).eval()
        if self.device == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        if auto_warmup:
            self.warmup()
    @torch.no_grad()
    def _extraer_estados_latentes(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Extrae activaciones ocultas de forma agnostica (Transformers modernos y modelos recurrentes)."""
        sig = inspect.signature(self.model.forward).parameters
        kwargs: dict = {}
        if attention_mask is not None and ("attention_mask" in sig or "kwargs" in sig):
            kwargs["attention_mask"] = attention_mask
        if "num_steps" in sig and num_steps is not None:
            kwargs["num_steps"] = num_steps
        if "output_hidden_states" in sig or "kwargs" in sig:
            kwargs["output_hidden_states"] = True

        out = self.model(input_ids, **kwargs)
        if hasattr(out, "latent_states") and out.latent_states is not None:
            return out.latent_states.float()
        if hasattr(out, "hidden_states") and out.hidden_states:
            idx_capa = max(1, int(len(out.hidden_states) * 0.70))
            idx_capa = min(idx_capa, len(out.hidden_states) - 1)
            return out.hidden_states[idx_capa].float()
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state.float()
        raise ValueError("El modelo no devolvio ni hidden_states ni latent_states.")

    @torch.no_grad()
    def warmup(self) -> None:
        v = self.pensar_latente("warmup", num_steps=4)["vector"].unsqueeze(0)
        b = F.normalize(v, dim=-1)
        _ = torch.topk((b @ b.T).squeeze(0), k=1)
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def pensar_latente(self, texto: str, num_steps: int | None = None, solo_ultimo: bool = False) -> dict:
        steps = num_steps or self.perfil_hw["steps_default"]
        ids = self.tokenizer(texto, return_tensors="pt", truncation=True, max_length=2048).to(self.device)["input_ids"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = self._extraer_estados_latentes(ids, num_steps=steps)
        vec = h[:, -1, :].squeeze(0) if solo_ultimo else torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {"vector": vec, "latencia_ms": (time.perf_counter() - t0) * 1000.0, "bucles": steps, "tokens_generados": 0}

    @torch.no_grad()
    def pensar_lote_latente(self, textos: list[str], num_steps: int | None = None) -> torch.Tensor:
        steps = num_steps or self.perfil_hw["steps_default"]
        bs = self.perfil_hw.get("batch_ingesta", 4)
        todos = []
        for i in range(0, len(textos), bs):
            sub = textos[i : i + bs]
            batch = self.tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.device)
            h = self._extraer_estados_latentes(batch["input_ids"], attention_mask=batch["attention_mask"], num_steps=steps)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            mean_v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            ult_idx = batch["attention_mask"].sum(dim=1) - 1
            last_v = h[torch.arange(h.size(0), device=self.device), ult_idx]
            todos.append(F.normalize(torch.cat([mean_v, last_v], dim=-1), dim=-1))
        return torch.cat(todos, dim=0)

    @torch.no_grad()
    def pensar_enjambre_multihop(self, consulta: str, banco_norm: torch.Tensor, docs_texto: list[str] | None = None, top_k: int = 3, num_steps: int | None = None) -> dict:
        steps = num_steps or self.perfil_hw["steps_default"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pasos = max(6, steps // 2)
        batch = self.tokenizer([consulta, f"Root cause and key evidence for: {consulta}"], return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        h_b = self._extraer_estados_latentes(batch["input_ids"], attention_mask=batch["attention_mask"], num_steps=pasos)
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean_b = (h_b * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        ult_idx = batch["attention_mask"].sum(dim=1) - 1
        last_b = h_b[torch.arange(h_b.size(0), device=self.device), ult_idx]
        q_persp = F.normalize(torch.cat([mean_b, last_b], dim=-1), dim=-1)
        sims_1 = q_persp @ banco_norm.T
        sim_latente = torch.maximum(sims_1[0], sims_1[1])
        sim_comb = (0.82 * sim_latente + 0.18 * _puntuacion_lexica_exacta(consulta, docs_texto).to(self.device)) if docs_texto else sim_latente
        idx1 = int(torch.argmax(sim_comb).item())
        conf = float(sim_comb[idx1].item())

        if docs_texto and idx1 < len(docs_texto) and top_k > 1:
            dim_mitad = banco_norm.shape[1] // 2
            q2 = F.normalize(self.pensar_latente(f"{consulta} {docs_texto[idx1]}", num_steps=pasos)["vector"][:dim_mitad].unsqueeze(0), dim=-1)
            sim2_lat = (q2 @ F.normalize(banco_norm[:, :dim_mitad], dim=-1).T).squeeze(0)
            sim2 = 0.82 * sim2_lat + 0.18 * _puntuacion_lexica_exacta(f"{consulta} {docs_texto[idx1]}", docs_texto).to(self.device)
            sim2[idx1] = -1.0
            idx2 = int(torch.argmax(sim2).item())
            top_indices = [idx1, idx2]
            for idx in torch.topk(torch.maximum(sim_comb, sim2), k=min(top_k + 2, banco_norm.shape[0])).indices.tolist():
                if idx not in top_indices and len(top_indices) < top_k:
                    top_indices.append(idx)
        else:
            top_indices = torch.topk(sim_comb, k=min(top_k, banco_norm.shape[0])).indices.tolist()

        if self.device == "cuda":
            torch.cuda.synchronize()
        return {"indices": top_indices, "latencia_ms": (time.perf_counter() - t0) * 1000.0, "confianza": round(conf, 4), "tokens_generados": 0}

    def exportar_paquete_latente(self, etiqueta: str, vector: torch.Tensor, modalidad: str = "texto") -> dict:
        buf = io.BytesIO()
        torch.save(vector.detach().cpu().to(torch.float16), buf)
        return {"protocolo": "ONP-v1", "modalidad": modalidad, "modelo": self.model_id, "dimension": int(vector.numel()), "etiqueta": etiqueta, "peso_bytes": len(buf.getvalue()), "tensor_b64": base64.b64encode(buf.getvalue()).decode("ascii")}

    def importar_paquete_latente(self, paquete: dict) -> torch.Tensor:
        vec = torch.load(io.BytesIO(base64.b64decode(paquete["tensor_b64"])), map_location=self.device, weights_only=True).float()
        return F.normalize(vec, dim=-1)

    def guardar_memoria(self, docs: list[str], banco: torch.Tensor, ruta: Path = MEMORIA_PATH_DEFAULT) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"docs": docs, "banco": banco.detach().cpu().to(self.perfil_hw.get("dtype_banco", torch.float16))}, ruta)

    def cargar_memoria(self, ruta: Path = MEMORIA_PATH_DEFAULT) -> tuple[list[str], torch.Tensor] | None:
        if not ruta.exists():
            return None
        d = torch.load(ruta, map_location=self.device, weights_only=True)
        return d["docs"], d["banco"].to(self.device).float()

    @torch.no_grad()
    def sintetizar_respuesta(self, pregunta: str, fragmentos: list[str], num_steps: int = 12) -> tuple[str, str]:
        evidencia = "\n".join(f"- {f}" for f in fragmentos)
        ids = self.tokenizer(f"Evidence:\n{evidencia}\n\nQuestion: {pregunta}\nDirect concise answer:", return_tensors="pt", truncation=True, max_length=1024).to(self.device)["input_ids"]
        gen_kwargs: dict = {"input_ids": ids, "max_new_tokens": 64, "do_sample": False, "pad_token_id": self.tokenizer.eos_token_id}
        if "num_steps" in inspect.signature(self.model.generate).parameters:
            gen_kwargs["num_steps"] = num_steps
        out = self.model.generate(**gen_kwargs)
        resp_txt = self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        return resp_txt or " | ".join(fragmentos), "neuralese-core"
