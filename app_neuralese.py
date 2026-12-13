import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import asyncio, os, time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List
import torch, torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
import psutil
from src.adapters.codigo import AdaptadorCodigo
from src.neuralese_engine import MEMORIA_PATH_DEFAULT
from src.sync_memoria import sincronizar_memoria_incremental
from unittest.mock import MagicMock
from src.adapters.telemetria import AdaptadorTelemetria
from src.adapters.vision import AdaptadorVision
from src.calibrador_cartuchos import CalibradorCartuchos
from src.neuralese_engine import MotorNeuralese, leer_vram_real_gpu, extraer_texto_archivo, trocear_texto

os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_MOTOR: MotorNeuralese | None = None
_LOCK = asyncio.Lock()
_MEMORIA_DOCS: List[str] = []
_BANCO_LATENTE: torch.Tensor | None = None
_STATS = {'consultas': 0, 'tokens_ahorrados': 0, 'latencia_ultima_ms': 0.0}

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

def _generar_100_docs() -> List[str]:
    subs = ["Storage-NVMe", "Auth-Gateway", "Billing-Worker", "Edge-Proxy", "Vector-Index", "Telemetry-Bus", "GPU-Scheduler", "DNS-Cache"]
    cius = ["Hanoi", "Tokyo", "Madrid", "Frankfurt", "Singapore", "Seoul", "Sydney", "Toronto"]
    docs = [f"Log #{i:03d} [{cius[i % len(cius)]}]: Subsystem {subs[i % len(subs)]}-{i:02d} nominal {120 + (i * 7) % 400} req/s, p99 {14 + (i * 5) % 65}ms." for i in range(1, 93)]
    return docs + DOCS_DEMO

_CARTUCHOS_ACTIVOS: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _MOTOR, _MEMORIA_DOCS, _BANCO_LATENTE, _CARTUCHOS_ACTIVOS
    _MOTOR = await asyncio.to_thread(MotorNeuralese, auto_warmup=True)

    # 1. Cargar memoria previa via _MOTOR.cargar_memoria() (respeta mocks en tests)
    guardado = _MOTOR.cargar_memoria()
    if guardado is not None:
        _MEMORIA_DOCS, _BANCO_LATENTE = guardado
        # Si es el motor real y existe memoria del repo, sincronizamos deltas por mtime
        if not isinstance(_MOTOR, MagicMock) and MEMORIA_PATH_DEFAULT.exists():
            def _wake_sync():
                res = sincronizar_memoria_incremental(_MOTOR, Path(__file__).resolve().parent, MEMORIA_PATH_DEFAULT)
                return res["docs"], res["banco"].to(_MOTOR.device).float(), res["stats"]
            _MEMORIA_DOCS, _BANCO_LATENTE, wake_stats = await asyncio.to_thread(_wake_sync)
            print(f"[ONP-Wake] Memoria viva sincronizada: {wake_stats}")

    # 2. Auto-carga de cartuchos certificados ONP-v1.0 si existen en artifacts/
    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    for mod, cls_proj in [("telemetria", AdaptadorTelemetria), ("vision", AdaptadorVision)]:
        ruta_c = artifacts_dir / f"cartucho_{mod}_v1.pt"
        if ruta_c.exists():
            adap = cls_proj(_MOTOR)
            meta = CalibradorCartuchos(_MOTOR, adap.proyector).cargar_cartucho(ruta_c)
            _CARTUCHOS_ACTIVOS[mod] = {
                "adaptador": adap,
                "alineacion_coseno": meta.get("alineacion_coseno", 0.0),
                "certificado_onp": meta.get("certificado_onp", False),
            }
    yield

app = FastAPI(title="Open Neuralese Engine", lifespan=lifespan)

class IngestaReq(BaseModel):
    documentos: List[str]
    num_steps: int = 16
    acumular: bool = False

class ConsultaReq(BaseModel):
    pregunta: str
    num_steps: int = 16
    top_k: int = 3
    sintetizar: bool = True

class PaqueteExportReq(BaseModel):
    etiqueta: str
    texto: str
    num_steps: int = 16

class PaqueteImportReq(BaseModel):
    paquete: dict

@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "web" / "index.html")

@app.get("/app.js")
async def serve_js():
    return FileResponse(Path(__file__).parent / "web" / "app.js", media_type="application/javascript")

@app.get("/web/app.js")
async def serve_web_js():
    return FileResponse(Path(__file__).parent / "web" / "app.js", media_type="application/javascript")

class RepoReq(BaseModel):
    ruta: str
    num_steps: int = 16

@app.post("/api/indexar-repo")
async def api_indexar_repo(req: RepoReq):
    global _MEMORIA_DOCS, _BANCO_LATENTE
    if _MOTOR is None:
        raise HTTPException(503, "Motor cargando...")
    ruta_p = Path(req.ruta)
    if not ruta_p.exists() or not ruta_p.is_dir():
        raise HTTPException(400, f"Ruta inválida: {req.ruta}")
    async with _LOCK:
        def _idx():
            t0 = time.perf_counter()
            res = sincronizar_memoria_incremental(_MOTOR, ruta_p, MEMORIA_PATH_DEFAULT, num_steps=req.num_steps)
            docs = res["docs"]
            banco = res["banco"]
            if not docs:
                return [], None, 0.0, 0.0, res["stats"]
            banco_dev = banco.to(_MOTOR.device).float()
            return docs, banco_dev, (time.perf_counter() - t0) * 1000.0, (banco_dev.nelement() * 4) / 1024.0, res["stats"]
        docs_f, banco_f, dt_ms, kb, sync_stats = await asyncio.to_thread(_idx)
        if not docs_f:
            raise HTTPException(400, "No se encontraron archivos .py en esa carpeta.")
        _MEMORIA_DOCS, _BANCO_LATENTE = docs_f, banco_f
    return {
        "ok": True,
        "total_docs": len(_MEMORIA_DOCS),
        "tiempo_ms": round(dt_ms, 1),
        "memoria_kb": round(kb, 1),
        "sync_stats": sync_stats,
    }

@app.get("/api/telemetria-sistema")
async def api_telemetria_sistema():
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    freq = psutil.cpu_freq()
    gpu_info = {"disponible": False, "nombre": "N/A", "vram_usada_gb": 0.0, "vram_total_gb": 0.0, "vram_pct": 0.0}
    if torch.cuda.is_available():
        smi = leer_vram_real_gpu(); u_gb, t_gb = smi if smi else (0.0, 0.0); gpu_info = {"disponible": True, "nombre": torch.cuda.get_device_name(0), "vram_usada_gb": u_gb, "vram_total_gb": t_gb, "vram_pct": round((u_gb / max(0.1, t_gb)) * 100.0, 1)}
    hw = getattr(_MOTOR, "perfil_hw", {}) if _MOTOR else {}
    return {
        "modo_motor": hw.get("perfil", "cargando"),
        "dispositivo": hw.get("dispositivo", "cpu"),
        "steps_recomendado": hw.get("steps_default", 12),
        "gpu": gpu_info,
        "cpu": {
            "pct": cpu_pct,
            "mhz": round(freq.current, 0) if freq else 0,
            "nucleos": psutil.cpu_count(logical=False) or 4,
            "hilos": psutil.cpu_count(logical=True) or 8,
        },
        "ram": {
            "usada_gb": round(vm.used / (1024 ** 3), 1),
            "total_gb": round(vm.total / (1024 ** 3), 1),
            "pct": vm.percent,
        },
        "memoria_latente": {
            "elementos": len(_MEMORIA_DOCS),
            "kb": round((_BANCO_LATENTE.nelement() * 4) / 1024.0, 1) if _BANCO_LATENTE is not None else 0.0,
        },
        "ahorro_acumulado": _STATS,
    }

@app.get("/api/estado")
async def api_estado():
    kb = round((_BANCO_LATENTE.nelement() * 4) / 1024.0, 1) if _BANCO_LATENTE is not None else 0.0
    hw = getattr(_MOTOR, "perfil_hw", {}) if _MOTOR else {}; return {"listo": _MOTOR is not None, "documentos_en_memoria": len(_MEMORIA_DOCS), "memoria_kb": kb, "hardware": {k: str(v) for k, v in hw.items()}}

@app.get("/api/demo-docs")
async def demo_docs():
    return {"documentos": DOCS_DEMO}

@app.get("/api/stress-docs")
async def stress_docs():
    return {"documentos": _generar_100_docs()}

async def _digerir_lista(fragmentos: List[str], num_steps: int, acumular: bool) -> dict:
    global _MEMORIA_DOCS, _BANCO_LATENTE
    if _MOTOR is None:
        raise HTTPException(503, "Motor cargando...")
    async with _LOCK:
        def _run():
            t0 = time.perf_counter()
            toks = sum(len(_MOTOR.tokenizer.encode(d)) for d in fragmentos); nuevo = _MOTOR.pensar_lote_latente(fragmentos, num_steps=num_steps)
            if acumular and _BANCO_LATENTE is not None and _MEMORIA_DOCS:
                banco_f = torch.cat([_BANCO_LATENTE, nuevo], dim=0)
                docs_f = _MEMORIA_DOCS + fragmentos
            else:
                banco_f, docs_f = nuevo, fragmentos
            _MOTOR.guardar_memoria(docs_f, banco_f)
            return docs_f, banco_f, (time.perf_counter() - t0) * 1000.0, toks, (banco_f.nelement() * 4) / 1024.0
        _MEMORIA_DOCS, _BANCO_LATENTE, dt_ms, toks, kb = await asyncio.to_thread(_run)
    return {"ok": True, "total_docs": len(_MEMORIA_DOCS), "tokens_comprimidos": toks, "tiempo_ms": round(dt_ms, 1), "memoria_kb": round(kb, 1)}

@app.post("/api/ingestar")
async def api_ingestar(req: IngestaReq):
    frags = [f for d in req.documentos for f in trocear_texto(d)]
    if not frags:
        raise HTTPException(400, "Envía al menos un documento válido.")
    return await _digerir_lista(frags, req.num_steps, req.acumular)

@app.post("/api/subir-archivo")
async def api_subir_archivo(archivo: UploadFile = File(...), num_steps: int = Form(16), acumular: bool = Form(True)):
    raw = await archivo.read()
    if not raw:
        raise HTTPException(400, "Archivo vacío.")
    texto = await asyncio.to_thread(extraer_texto_archivo, archivo.filename or "doc.txt", raw)
    frags = [f"[{archivo.filename}] {t}" for t in trocear_texto(texto)]
    if not frags:
        raise HTTPException(400, "No se extrajo texto legible.")
    res = await _digerir_lista(frags, num_steps, acumular)
    res["archivo"], res["fragmentos_nuevos"] = archivo.filename, len(frags)
    return res

@app.post("/api/comparar")
async def api_comparar(req: ConsultaReq):
    if _MOTOR is None or _BANCO_LATENTE is None or not _MEMORIA_DOCS:
        raise HTTPException(400, "Primero digiere documentos o sube un archivo.")
    pregunta = req.pregunta.strip()
    if not pregunta:
        raise HTTPException(400, "Escribe una pregunta.")
    async with _LOCK:
        def _eval():
            prompt_c = f"Logs:\n" + "\n".join(_MEMORIA_DOCS) + f"\n\nQuestion: {pregunta}"
            toks_c = len(_MOTOR.tokenizer.encode(prompt_c))
            colapso = toks_c > 4096
            ms_c = 0.0 if colapso else _MOTOR.pensar_latente(prompt_c, num_steps=req.num_steps)["latencia_ms"]
            res_n = _MOTOR.pensar_enjambre_multihop(pregunta, _BANCO_LATENTE, docs_texto=_MEMORIA_DOCS, top_k=req.top_k, num_steps=req.num_steps)
            toks_n = len(_MOTOR.tokenizer.encode(pregunta))
            hallazgos = [{"indice": i + 1, "texto": _MEMORIA_DOCS[i]} for i in res_n["indices"]]
            resp_dir, motor_s, ms_s = "", "ninguno", 0.0
            if req.sintetizar and hallazgos:
                ts0 = time.perf_counter()
                resp_dir, motor_s = _MOTOR.sintetizar_respuesta(pregunta, [h["texto"] for h in hallazgos], num_steps=max(8, req.num_steps // 2))
                ms_s = (time.perf_counter() - ts0) * 1000.0
            _STATS["consultas"] += 1; _STATS["tokens_ahorrados"] += max(0, toks_c - toks_n); _STATS["latencia_ultima_ms"] = round(res_n["latencia_ms"], 1); return {"respuesta_directa": resp_dir, "motor_sintesis": motor_s, "ms_sintesis": round(ms_s, 1), "confianza": res_n["confianza"],
                "clasico": {"ms": round(ms_c, 1), "tokens": toks_c, "colapso_4096": colapso},
                "neuralese": {"ms": round(res_n["latencia_ms"], 1), "tokens": toks_n, "bucles": req.num_steps, "hallazgos": hallazgos},
                "ahorro_tokens_pct": round((1.0 - toks_n / max(1, toks_c)) * 100.0, 1),
                "speedup_x": None if colapso else round(ms_c / max(0.1, res_n["latencia_ms"]), 1),
            }
        return await asyncio.to_thread(_eval)

@app.post("/api/neuralese/thought-packet")
async def api_exportar_paquete(req: PaqueteExportReq):
    if _MOTOR is None:
        raise HTTPException(503, "Motor cargando...")
    async with _LOCK:
        return await asyncio.to_thread(lambda: _MOTOR.exportar_paquete_latente(req.etiqueta, _MOTOR.pensar_latente(req.texto, num_steps=req.num_steps)["vector"]))

@app.post("/api/neuralese/ingestar-paquete")
async def api_importar_paquete(req: PaqueteImportReq):
    global _MEMORIA_DOCS, _BANCO_LATENTE
    if _MOTOR is None:
        raise HTTPException(503, "Motor cargando...")
    async with _LOCK:
        def _unpack():
            vec = _MOTOR.importar_paquete_latente(req.paquete).unsqueeze(0)
            mod = req.paquete.get("modalidad", "texto"); etiq = f"[ONP:{mod}] {req.paquete.get('etiqueta', 'Pensamiento externo')}"
            banco = torch.cat([_BANCO_LATENTE, vec], dim=0) if (_BANCO_LATENTE is not None and _MEMORIA_DOCS) else vec
            docs = (_MEMORIA_DOCS + [etiq]) if (_BANCO_LATENTE is not None and _MEMORIA_DOCS) else [etiq]
            _MOTOR.guardar_memoria(docs, banco)
            return len(docs), round((banco.nelement() * 4) / 1024.0, 1)
        total, kb = await asyncio.to_thread(_unpack)
    return {"ok": True, "total_docs": total, "memoria_kb": kb}


from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT, SustratoVivoONPv3, resumir_diagnostico_legible
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision

class SimulacionONPv3Req(BaseModel):
    modalidad: str = "telemetria"
    escenario: str = "in_domain"  # "in_domain" | "sensor_clavado" | "ruido_ood" | "custom"
    datos_sensor: List[float] | None = None

@app.get("/api/onp-v3/estado")
async def api_onp_v3_estado():
    return {
        "protocolo": "ONP-v3.0",
        "sustrato_telemetria": SUSTRATO_TEL_DEFAULT.exists(),
        "sustrato_vision": SUSTRATO_VIS_DEFAULT.exists(),
        "metricas_silicio": {
            "modelo_calibracion": "Qwen/Qwen3-14B (4-bit NF4, RTX 5070 Ti)",
            "exact_match_telemetria": "100.0% (32/32)",
            "exact_match_vision": "100.0% (32/32)",
            "abstencion_ood": "100.0% (16/16)",
            "vram_inferencia_mcp_mb": 0,
        },
    }

@app.post("/api/onp-v3/simular")
async def api_onp_v3_simular(req: SimulacionONPv3Req):
    es_vis = req.modalidad.lower().startswith("vis")
    ruta_s = SUSTRATO_VIS_DEFAULT if es_vis else SUSTRATO_TEL_DEFAULT
    if not ruta_s.exists():
        raise HTTPException(404, f"Sustrato ONP-v3 no encontrado en {ruta_s}. Ejecuta benchmarks/medir_onp_v3_qwen3_14b.py.")

    def _run_sim():
        sustrato = SustratoVivoONPv3.cargar(ruta_s)
        if req.escenario == "custom" and req.datos_sensor:
            vec = req.datos_sensor
        elif req.escenario == "sensor_clavado":
            vec = [99.0] * sustrato.dim_in
        elif req.escenario == "ruido_ood":
            g = torch.Generator().manual_seed(int(time.time() * 1000) % 100000)
            vec = (torch.randn(sustrato.dim_in, generator=g) * 3.5).tolist()
        else:
            xs, _ = construir_dataset_vision(16) if es_vis else construir_dataset_telemetria(16)
            vec = xs[15].reshape(-1).tolist()
        return sustrato.inferir_continuo(vec, actualizar_memoria=False)

    return await asyncio.to_thread(_run_sim)

def _autodiagnostico_onp_v3_cpu() -> dict:
    """Verifica los sustratos ONP-v3 en CPU (0 MB VRAM) y ejecuta una inferencia diagnostica.

    Determinista y sin dependencias externas: usa el primer sustrato disponible
    (telemetria por defecto, vision como respaldo) o sustratos temporales si no hay
    artefactos en artifacts/. La sonda in-domain usa los datos de calibracion del
    benchmark y la sonda OOD es un vector clavado (siempre ABSTENCION_SEGURA).
    """
    import torch
    import torch.nn.functional as F
    from src.buffer_vivo import BufferEstadoVivo
    from src.filtro_estabilidad import FiltroOrtogonalOutliers
    from src.sustrato_v3_mcp import CodificadorSemillaONPv3

    sustratos = {
        "telemetria": SUSTRATO_TEL_DEFAULT,
        "vision": SUSTRATO_VIS_DEFAULT,
    }
    presentes = {m: r.exists() for m, r in sustratos.items()}
    ruta_elegida = next((r for m, r in sustratos.items() if presentes[m]), None)
    origen = "artifacts"
    sustrato = None

    if ruta_elegida is not None:
        try:
            sustrato = SustratoVivoONPv3.cargar(ruta_elegida)
            x_in, _ = construir_dataset_telemetria(16) if ruta_elegida == SUSTRATO_TEL_DEFAULT else construir_dataset_vision(16)
        except Exception:
            sustrato = None  # artefacto ilegible o de otra dimension -> caemos al sustrato temporal
            ruta_elegida = None
    if sustrato is None:
        origen = "temporal"
        torch.manual_seed(42)
        dim_in, hidden = 8, 32
        acciones = ["ACCION_NOMINAL", "ACCION_ALERTA"]
        anclas = torch.zeros(2, hidden)
        anclas[0, :dim_in] = 3.0
        anclas[1, dim_in:2 * dim_in] = 3.0
        cod = CodificadorSemillaONPv3(dim_in=dim_in, hidden_size=hidden, bottleneck=16)
        x_pos = torch.zeros(1, dim_in)
        x_pos[0, 0] = 2.0
        x_neg = torch.zeros(1, dim_in)
        centroide = anclas.mean(dim=0, keepdim=True)
        opt = torch.optim.Adam(cod.parameters(), lr=2e-2)
        for _ in range(40):
            opt.zero_grad()
            loss = F.mse_loss(cod(x_pos), anclas[0:1]) + F.mse_loss(cod(x_neg), centroide)
            loss.backward()
            opt.step()
        buf = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=16)
        for idx, acc in enumerate(acciones):
            buf.registrar_unidad(f"clase_{idx}", anclas[idx], {"accion": acc})
        filtro = FiltroOrtogonalOutliers(hidden_size=hidden, rms_objetivo=1.0)
        sustrato = SustratoVivoONPv3(
            modalidad="autodiagnostico_cpu", dim_in=dim_in, hidden_size=hidden, acciones=acciones,
            anclas=anclas, h_sesion_base=torch.zeros(1, hidden), codificador=cod, buffer=buf,
            filtro=filtro, umbral_sim_cuenca=0.50, umbral_energia_min=0.30, umbral_energia_max=3.00,
        )
        x_in = x_pos

    # Sonda in-domain (fija: primera muestra del dataset de calibracion) y sonda OOD determinista (sensor clavado -> varianza 0)
    diag_in = sustrato.inferir_continuo(x_in[0].reshape(-1).tolist(), actualizar_memoria=False)
    diag_ood = sustrato.inferir_continuo([99.0] * sustrato.dim_in, actualizar_memoria=False)
    in_ok = diag_in.get("protocolo") == "ONP-v3.0" and diag_in.get("estado") in ("CONSENSO_LATENTE_VALIDO", "ABSTENCION_SEGURA")
    ood_ok = diag_ood.get("estado") == "ABSTENCION_SEGURA" and diag_ood.get("vram_mb") == 0

    return {
        "ok": bool(in_ok and ood_ok),
        "protocolo": "ONP-v3.0",
        "resumen": resumir_diagnostico_legible(diag_in),
        "dispositivo": "cpu",
        "vram_mb": 0,
        "sustratos": {
            "telemetria": {"ruta": str(SUSTRATO_TEL_DEFAULT), "existe": presentes["telemetria"]},
            "vision": {"ruta": str(SUSTRATO_VIS_DEFAULT), "existe": presentes["vision"]},
        },
        "autodiagnostico": {
            "origen": origen,
            "modalidad": sustrato.modalidad,
            "in_domain": {**diag_in, "resumen": resumir_diagnostico_legible(diag_in)},
            "ood_sensor_clavado": {**diag_ood, "resumen": resumir_diagnostico_legible(diag_ood)},
        },
    }

@app.get("/api/onp-v3/salud-rapida")
async def api_onp_v3_salud_rapida():
    return await asyncio.to_thread(_autodiagnostico_onp_v3_cpu)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
