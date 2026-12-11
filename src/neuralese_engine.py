import os
os.environ['HF_HOME'] = r'J:\huggingface_cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import base64, io, json, os, time, urllib.request
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", r"J:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
MODEL_ID_DEFAULT = "tomg-group-umd/huginn-0125"
MEMORIA_PATH_DEFAULT = Path(__file__).resolve().parent.parent / "artifacts" / "memoria_viva.pt"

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

class PuenteNeuralese(nn.Module):
    def __init__(self, dim_in: int = 10560, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden_dim), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden_dim, 1))
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)

class MotorNeuralese:
    def __init__(self, model_id: str = MODEL_ID_DEFAULT, device: str = "cuda", auto_warmup: bool = True):
        self.model_id, self.device = model_id, device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device, trust_remote_code=True).eval()
        if auto_warmup:
            self.warmup()

    @torch.no_grad()
    def warmup(self) -> None:
        v = self.pensar_latente("warmup", num_steps=4)["vector"].unsqueeze(0)
        b = F.normalize(v, dim=-1)
        _ = torch.topk((b @ b.T).squeeze(0), k=1)
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def pensar_latente(self, texto: str, num_steps: int = 16, solo_ultimo: bool = False) -> dict:
        ids = self.tokenizer(texto, return_tensors="pt", truncation=True, max_length=2048).to(self.device)["input_ids"]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = self.model(ids, num_steps=num_steps).latent_states.float()
        vec = h[:, -1, :].squeeze(0) if solo_ultimo else torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)
        if self.device == "cuda":
            torch.cuda.synchronize()
        return {"vector": vec, "latencia_ms": (time.perf_counter() - t0) * 1000.0, "bucles": num_steps, "tokens_generados": 0}

    @torch.no_grad()
    def pensar_enjambre_multihop(self, consulta: str, banco_norm: torch.Tensor, docs_texto: list[str] | None = None, top_k: int = 3, num_steps: int = 16) -> dict:
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pasos = max(6, num_steps // 2)
        batch = self.tokenizer([consulta, f"Root cause and key evidence for: {consulta}"], return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        h_b = self.model(batch["input_ids"], attention_mask=batch["attention_mask"], num_steps=pasos).latent_states.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        mean_b = (h_b * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        q_persp = F.normalize(torch.cat([mean_b, h_b[:, -1, :]], dim=-1), dim=-1)
        sims_1 = q_persp @ banco_norm.T
        sim_comb = torch.maximum(sims_1[0], sims_1[1])
        idx1 = int(torch.argmax(sim_comb).item())
        conf = float(sim_comb[idx1].item())

        if docs_texto and idx1 < len(docs_texto) and top_k > 1:
            q2 = F.normalize(self.pensar_latente(f"{consulta} {docs_texto[idx1]}", num_steps=pasos)["vector"][:5280].unsqueeze(0), dim=-1)
            sim2 = (q2 @ F.normalize(banco_norm[:, :5280], dim=-1).T).squeeze(0)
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

    def exportar_paquete_latente(self, etiqueta: str, vector: torch.Tensor) -> dict:
        buf = io.BytesIO()
        torch.save(vector.detach().cpu().to(torch.float16), buf)
        return {"protocolo": "ONP-v1", "modelo": self.model_id, "dimension": int(vector.numel()), "etiqueta": etiqueta, "peso_bytes": len(buf.getvalue()), "tensor_b64": base64.b64encode(buf.getvalue()).decode("ascii")}

    def importar_paquete_latente(self, paquete: dict) -> torch.Tensor:
        vec = torch.load(io.BytesIO(base64.b64decode(paquete["tensor_b64"])), map_location=self.device, weights_only=True).float()
        return F.normalize(vec, dim=-1)

    def guardar_memoria(self, docs: list[str], banco: torch.Tensor, ruta: Path = MEMORIA_PATH_DEFAULT) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"docs": docs, "banco": banco.detach().cpu()}, ruta)

    def cargar_memoria(self, ruta: Path = MEMORIA_PATH_DEFAULT) -> tuple[list[str], torch.Tensor] | None:
        if not ruta.exists():
            return None
        d = torch.load(ruta, map_location=self.device, weights_only=True)
        return d["docs"], d["banco"].to(self.device)

    @torch.no_grad()
    def sintetizar_respuesta(self, pregunta: str, fragmentos: list[str], num_steps: int = 12) -> tuple[str, str]:
        evidencia = "\n".join(f"- {f}" for f in fragmentos)
        try:
            payload = json.dumps({"messages": [{"role": "system", "content": "Responde claro y directo usando SOLO la evidencia dada."}, {"role": "user", "content": f"Evidencia:\n{evidencia}\n\nPregunta: {pregunta}"}], "max_tokens": 150, "temperature": 0.1}).encode("utf-8")
            req = urllib.request.Request("http://127.0.0", data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
                if txt:
                    return txt, "turbo-local-8080"
        except Exception:
            pass
        ids = self.tokenizer(f"Evidence:\n{evidencia}\n\nQuestion: {pregunta}\nDirect concise answer:", return_tensors="pt", truncation=True, max_length=1024).to(self.device)["input_ids"]
        out = self.model.generate(input_ids=ids, max_new_tokens=64, do_sample=False, num_steps=num_steps, pad_token_id=self.tokenizer.eos_token_id)
        resp_txt = self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        return resp_txt or " | ".join(fragmentos), "huginn-autonomo"
