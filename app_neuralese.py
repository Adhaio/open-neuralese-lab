import os
os.environ.setdefault("HF_HOME", r"J:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.neuralese_engine import MotorNeuralese

_MOTOR: MotorNeuralese | None = None
_LOCK = asyncio.Lock()
_MEMORIA_DOCS: List[str] = []
_BANCO_LATENTE: torch.Tensor | None = None

DOCS_DEMO = [
    "Log #01 [Hanoi]: Core service Checkout-Engine crashed with error ERR_POOL_EXHAUSTED during flash sale.",
    "Log #02 [Hanoi]: Root cause of ERR_POOL_EXHAUSTED was idle connection reaper disabled in ConfigMap v8.4.",
    "Log #03 [Madrid]: Satellite uplink SAT-EU2 suffered 100% packet drop between 03:10 and 03:22 UTC.",
    "Log #04 [Madrid]: Downlink blackout on SAT-EU2 was triggered by automatic thermal shutdown on transponder TX-9.",
    "Log #05 [Tokyo]: Distributed lock manager LockSRV entered split-brain mode across availability zones.",
    "Log #06 [Tokyo]: Split-brain event in LockSRV originated from NTP clock drift exceeding 450ms on node JP-04.",
    "Log #07 [Singapore]: Inference cluster LLM-SG1 throttled batch generation to 4 tokens/sec.",
    "Log #08 [Singapore]: Throughput drop on LLM-SG1 occurred because PCIe bus downgraded from Gen5 x16 to Gen3 x4.",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _MOTOR
    _MOTOR = await asyncio.to_thread(MotorNeuralese, auto_warmup=True)
    yield

app = FastAPI(title="Neuralese Lab HUD", lifespan=lifespan)

class IngestaReq(BaseModel):
    documentos: List[str]
    num_steps: int = 16

class ConsultaReq(BaseModel):
    pregunta: str
    num_steps: int = 16
    top_k: int = 2

@app.get("/app.js")
async def serve_js():
    return FileResponse(Path(__file__).parent / "web" / "app.js", media_type="application/javascript")

@app.get("/web/app.js")
async def serve_web_js():
    return FileResponse(Path(__file__).parent / "web" / "app.js", media_type="application/javascript")

@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "web" / "index.html")

@app.get("/api/demo-docs")
async def demo_docs():
    return {"documentos": DOCS_DEMO}

@app.post("/api/ingestar")
async def api_ingestar(req: IngestaReq):
    global _MEMORIA_DOCS, _BANCO_LATENTE
    if _MOTOR is None:
        raise HTTPException(503, "Motor cargando...")
    docs_limpios = [d.strip() for d in req.documentos if d.strip()]
    if not docs_limpios:
        raise HTTPException(400, "Envía al menos un documento.")

    async with _LOCK:
        def _run():
            t0 = time.perf_counter()
            vecs = []
            toks = 0
            for d in docs_limpios:
                toks += len(_MOTOR.tokenizer.encode(d))
                vecs.append(_MOTOR.pensar_latente(d, num_steps=req.num_steps)["vector"])
            banco = F.normalize(torch.stack(vecs), dim=-1)
            dt = (time.perf_counter() - t0) * 1000.0
            kb = (banco.nelement() * 4) / 1024.0
            return banco, dt, toks, kb

        banco, dt_ms, toks, kb = await asyncio.to_thread(_run)
        _MEMORIA_DOCS = docs_limpios
        _BANCO_LATENTE = banco

    return {
        "ok": True,
        "total_docs": len(docs_limpios),
        "tokens_comprimidos": toks,
        "tiempo_ms": round(dt_ms, 1),
        "memoria_kb": round(kb, 1),
    }

@app.post("/api/comparar")
async def api_comparar(req: ConsultaReq):
    if _MOTOR is None or _BANCO_LATENTE is None:
        raise HTTPException(400, "Primero digiere documentos en la memoria latente.")
    pregunta = req.pregunta.strip()
    if not pregunta:
        raise HTTPException(400, "Escribe una pregunta.")

    async with _LOCK:
        def _eval():
            # 1. Modo Clásico (lee todos los textos en tokens)
            texto_full = "\n".join(_MEMORIA_DOCS)
            prompt_clasico = f"Logs:\n{texto_full}\n\nQuestion: {pregunta}"
            toks_clasico = len(_MOTOR.tokenizer.encode(prompt_clasico))
            if toks_clasico <= 4096:
                res_c = _MOTOR.pensar_latente(prompt_clasico, num_steps=req.num_steps)
                ms_clasico = res_c["latencia_ms"]
                colapso_clasico = False
            else:
                ms_clasico = 0.0
                colapso_clasico = True

            # 2. Modo Neuralese Multi-Hop (0 tokens de contexto leídos)
            res_n = _MOTOR.pensar_multihop(
                pregunta, _BANCO_LATENTE, top_k=req.top_k, num_steps=req.num_steps
            )
            toks_neuralese = len(_MOTOR.tokenizer.encode(pregunta))
            hallazgos = [
                {"indice": i + 1, "texto": _MEMORIA_DOCS[i]} for i in res_n["indices"]
            ]

            ahorro = round((1.0 - toks_neuralese / max(1, toks_clasico)) * 100.0, 1)
            speedup = (
                round(ms_clasico / max(0.1, res_n["latencia_ms"]), 1)
                if not colapso_clasico
                else None
            )

            return {
                "clasico": {
                    "ms": round(ms_clasico, 1),
                    "tokens": toks_clasico,
                    "colapso_4096": colapso_clasico,
                },
                "neuralese": {
                    "ms": round(res_n["latencia_ms"], 1),
                    "tokens": toks_neuralese,
                    "bucles": req.num_steps,
                    "hallazgos": hallazgos,
                },
                "ahorro_tokens_pct": ahorro,
                "speedup_x": speedup,
            }

        return await asyncio.to_thread(_eval)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
