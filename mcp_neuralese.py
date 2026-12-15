
def _tool_consultar_memoria_episodica(args: dict) -> dict:
    from src.memoria_episodica_onp import MEMORIA_EPISODICA_PATH, ProyectorMemoriaEpisodicaONP
    if not MEMORIA_EPISODICA_PATH.exists():
        return {"estado": "ABSTENCION_SEGURA", "motivo": "Indice episodico no generado aun.", "resultados": [], "vram_mb": 0}
    proy = ProyectorMemoriaEpisodicaONP.cargar(MEMORIA_EPISODICA_PATH)
    return proy.consultar(str(args.get("consulta", "")), top_k=int(args.get("top_k", 3)))

import json, os, sys, urllib.request
from pathlib import Path
import torch
from src.adapters.codigo import AdaptadorCodigo
from src.neuralese_engine import MEMORIA_PATH_DEFAULT, _puntuacion_lexica_exacta
from src.sync_memoria import sincronizar_memoria_incremental
from src.onp_bridge import ONPBridge, CodificadorZeroVRAM
from src.sustrato_v3_mcp import (
    SUSTRATO_TEL_DEFAULT,
    SUSTRATO_VIS_DEFAULT,
    SustratoVivoONPv3,
)

BASE_URL = "http://127.0.0.1:8010"

# ---- Hallazgo M1: validador de rutas seguras (anti path-traversal) ----

ENV_BASE_DIR = "NEURALESE_BASE_DIR"

def directorio_base_permitido() -> Path:
    """Directorio base permitido para cualquier ruta recibida por MCP.

    La variable de entorno NEURALESE_BASE_DIR tiene prioridad (se lee en cada
    llamada para permitir el aislamiento en tests); si no está, el propio
    directorio del módulo (raíz del laboratorio). Siempre resuelto con resolve().
    """
    configurado = os.environ.get(ENV_BASE_DIR, "").strip()
    base = Path(configurado) if configurado else Path(__file__).parent
    return base.resolve()

def validar_ruta_segura(ruta: str | Path | None, base: Path | None = None) -> Path:
    """Verifica (hallazgo M1) que `ruta` queda dentro del directorio base permitido.

    Resuelve con Path.resolve() y comprueba la contención con relative_to()
    (seguro a nivel de componentes: un directorio hermano con prefijo de nombre
    similar, p.ej. tmp vs tmp_hermano, NO cuela). Lanza ValueError con la marca
    RUTA_BLOQUEADA ante intentos de path traversal (`..` o rutas absolutas
    externas), rutas no resolvibles o rutas vacías/None.
    """
    base_res = Path(base).resolve() if base is not None else directorio_base_permitido()
    if ruta is None or not str(ruta).strip():
        raise ValueError(f"[RUTA_BLOQUEADA] Ruta vacía o inválida (base permitida: {base_res}).")
    cruda = Path(str(ruta))
    candidato = cruda if cruda.is_absolute() else Path.cwd() / cruda
    try:
        resuelto = candidato.resolve()
    except OSError as e:
        raise ValueError(f"[RUTA_BLOQUEADA] La ruta '{ruta}' no se puede resolver: {e}") from e
    try:
        resuelto.relative_to(base_res)
    except ValueError:
        raise ValueError(
            f"[RUTA_BLOQUEADA] La ruta '{ruta}' queda fuera del directorio base permitido ({base_res})."
        ) from None
    return resuelto

def _post(ruta: str, datos: dict) -> dict:
    req = urllib.request.Request(f"{BASE_URL}{ruta}", data=json.dumps(datos).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))

def _buscar_en_mapa_dormido(pregunta: str, top_k: int = 3, memoria_path: Path = MEMORIA_PATH_DEFAULT, raiz_repo: Path = Path(".")) -> str:
    """Lee memoria_viva.pt en disco (0 VRAM, 0 CPU) + escaneo AST fresco si el servidor esta apagado."""
    docs = []
    if memoria_path.exists():
        data = torch.load(memoria_path, map_location="cpu", weights_only=True)
        docs = data.get("docs", [])
    locales = [u["texto_latente"] for u in AdaptadorCodigo.extraer_unidades_ast(raiz_repo)]
    pool = list(dict.fromkeys(locales + docs))
    if not pool:
        return "Mapa dormido vacio. Arranca Neuralese o indexa el repositorio."
    scores = _puntuacion_lexica_exacta(pregunta, pool)
    top_idx = torch.topk(scores, k=min(top_k, len(pool))).indices.tolist()
    hallazgos = "\n".join(f"- #{i+1}: {pool[i]}" for i in top_idx)
    return f"[Modo Mapa Dormido · 0 MB VRAM · Escaneo incremental local]\n{hallazgos}"

def _resolver_ruta_sustrato(modalidad: str, ruta_sustrato: str | None = None) -> Path:
    if ruta_sustrato:
        # M1: la ruta explícita del cliente pasa por el validador; los defaults
        # confusables (SUSTRATO_*_DEFAULT) ya son internos y no se validan.
        return validar_ruta_segura(ruta_sustrato)
    return SUSTRATO_VIS_DEFAULT if modalidad.lower().startswith("vis") else SUSTRATO_TEL_DEFAULT

def auditar_sustrato_salud(ruta: str | Path) -> dict:
    """Audita metadatos de un sustrato ONP-v3 (.pt) sin construir modulos ni tocar GPU (0 MB VRAM).

    Lee solo el payload de metadatos con torch.load(map_location='cpu', weights_only=True)
    y devuelve modalidad, dim_in, hidden_size, numero de acciones y umbrales OOD.
    """
    p = Path(ruta)
    if not p.exists():
        return {"ruta": str(p), "estado": "AUSENTE", "vram_mb": 0}
    data = torch.load(p, map_location="cpu", weights_only=True)
    protocolo = str(data.get("protocol_version", "DESCONOCIDO"))
    if protocolo != "ONP-v3.0":
        return {"ruta": str(p), "estado": "INCOMPATIBLE", "protocolo": protocolo, "vram_mb": 0}
    acciones = [str(a) for a in data.get("acciones", [])]
    return {
        "ruta": str(p),
        "estado": "SALUDABLE",
        "protocolo": protocolo,
        "modalidad": str(data.get("modalidad", "desconocida")),
        "dim_in": int(data.get("dim_in", 0)),
        "hidden_size": int(data.get("hidden_size", 0)),
        "num_acciones": len(acciones),
        "acciones": acciones,
        "umbrales_ood": {
            "sim_cuenca": float(data.get("umbral_sim_cuenca", 0.45)),
            "energia_min": float(data.get("umbral_energia_min", 0.25)),
            "energia_max": float(data.get("umbral_energia_max", 3.0)),
        },
        "vram_mb": 0,
    }

TOOLS = [
    {"name": "neuralese_indexar_repo", "description": "Indexa un repositorio de codigo Python en memoria latente (0 tokens, con fallback incremental Zero-VRAM si el servidor esta dormido).", "inputSchema": {"type": "object", "properties": {"ruta": {"type": "string"}}, "required": ["ruta"]}},
    {"name": "neuralese_buscar_codigo", "description": "Localiza archivos, funciones y lineas exactas (<200ms, ahorro >99% tokens) incluso con el servidor dormido.", "inputSchema": {"type": "object", "properties": {"pregunta": {"type": "string"}, "top_k": {"type": "integer", "default": 3}}, "required": ["pregunta"]}},
    {"name": "neuralese_inspeccionar_cartucho", "description": "Audita metadatos, peso en KB y certificacion ONP-v1/v2 de un cartucho .pt con 0 MB VRAM.", "inputSchema": {"type": "object", "properties": {"ruta_cartucho": {"type": "string"}}, "required": ["ruta_cartucho"]}},
    {
        "name": "neuralese_ejecutar_pensamiento_continuo",
        "description": "Ejecuta razonamiento continuo ONP-v3 (BufferEstadoVivo + FiltroOrtogonalOutliers + Doble Blindaje OOD Coseno+Energia) con 0 MB VRAM y garantiza abstencion segura ante ruido.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "datos_sensor": {"type": "array", "items": {"type": "number"}},
                "modalidad": {"type": "string", "default": "telemetria"},
                "ruta_sustrato": {"type": "string"},
                "actualizar_memoria": {"type": "boolean", "default": False},
            },
            "required": ["datos_sensor"],
        },
    },
    {
        "name": "neuralese_auditar_salud_sustratos",
        "description": "Audita la salud (0 MB VRAM, sin GPU) de los sustratos ONP-v3: por defecto artifacts/sustrato_telemetria_onp_v3.pt y artifacts/sustrato_vision_onp_v3.pt; devuelve modalidad, dim_in, hidden_size, numero de acciones y umbrales OOD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rutas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Rutas .pt de sustratos a auditar; por defecto los sustratos telemetria y vision ONP-v3.",
                },
            },
        },
    },
]

RESOURCES = [
    {
        "uri": "onp://estado/sustrato_vivo",
        "name": "Telemetria Sustrato Dinamico ONP-v3",
        "description": "Estado del protocolo ONP-v3 (100% EM out-of-sample, doble blindaje OOD, 0 MB VRAM).",
        "mimeType": "application/json",
    }
]

def procesar_mensaje_mcp(msg: dict, memoria_path: Path = MEMORIA_PATH_DEFAULT) -> dict | None:
    mid, metodo = msg.get("id"), msg.get("method", "")
    if metodo == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}, "resources": {}}, "serverInfo": {"name": "neuralese-mcp", "version": "1.3.0"}}
    elif metodo == "tools/list":
        res = {"tools": TOOLS}
    elif metodo == "resources/list":
        res = {"resources": RESOURCES}
    elif metodo == "resources/read":
        uri = msg.get("params", {}).get("uri", "")
        if uri == "onp://estado/sustrato_vivo":
            estado = {
                "protocolo": "ONP-v3.0",
                "sustrato_telemetria_disponible": SUSTRATO_TEL_DEFAULT.exists(),
                "sustrato_vision_disponible": SUSTRATO_VIS_DEFAULT.exists(),
                "blindaje_ood": "Coseno Centrado + Ratio de Energia",
                "vram_mb": 0,
            }
            res = {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(estado, ensure_ascii=False)}]}
        else:
            res = {"contents": []}
    elif metodo == "tools/call":
        nombre, args = msg["params"]["name"], msg["params"].get("arguments", {})
        if nombre == "neuralese_ejecutar_pensamiento_continuo":
            try:
                ruta_s = _resolver_ruta_sustrato(args.get("modalidad", "telemetria"), args.get("ruta_sustrato"))
                sustrato = SustratoVivoONPv3.cargar(ruta_s)
                salida_v3 = sustrato.inferir_continuo(
                    datos_sensor=args["datos_sensor"],
                    actualizar_memoria=bool(args.get("actualizar_memoria", False)),
                )
                texto = json.dumps(salida_v3, ensure_ascii=False)
            except Exception as e:
                texto = json.dumps({"protocolo": "ONP-v3.0", "estado": "ERROR_SUSTRATO", "detalle": str(e)}, ensure_ascii=False)
        elif nombre == "neuralese_inspeccionar_cartucho":
            try:
                meta = ONPBridge.inspeccionar_cartucho(validar_ruta_segura(args["ruta_cartucho"]))
                texto = json.dumps(meta, ensure_ascii=False)
            except ValueError as e:
                texto = str(e)
            except Exception as e:
                texto = f"Error inspeccionando cartucho: {e}"
        elif nombre == "neuralese_consultar_memoria_episodica":
            texto = json.dumps(_tool_consultar_memoria_episodica(args), ensure_ascii=False)
        elif nombre == "neuralese_auditar_salud_sustratos":
            try:
                rutas_dadas = args.get("rutas")
                if rutas_dadas:
                    # M1: validar cada ruta SUMINISTRADA; los defaults internos son confiables.
                    rutas = [str(validar_ruta_segura(r)) for r in rutas_dadas]
                else:
                    rutas = [str(SUSTRATO_TEL_DEFAULT), str(SUSTRATO_VIS_DEFAULT)]
                informes = [auditar_sustrato_salud(r) for r in rutas]
                resumen = {i["ruta"]: i["estado"] for i in informes}
                texto = json.dumps(
                    {"protocolo": "ONP-v3.0", "auditoria": "salud_sustratos", "informes": informes, "resumen": resumen, "vram_mb": 0},
                    ensure_ascii=False,
                )
            except Exception as e:
                texto = json.dumps({"protocolo": "ONP-v3.0", "estado": "ERROR_AUDITORIA", "detalle": str(e)}, ensure_ascii=False)
        elif nombre == "neuralese_indexar_repo":
            try:
                # M1: validar ANTES de tocar red o disco; un ValueError aquí NUNCA
                # debe caer en el fallback Zero-VRAM (escribiría memoria_path).
                ruta_segura = validar_ruta_segura(args["ruta"])
                try:
                    out = _post("/api/indexar-repo", {"ruta": str(ruta_segura)})
                    texto = f"Indexadas {out['total_docs']} unidades en {out['tiempo_ms']} ms ({out['memoria_kb']} KB)."
                except Exception:
                    sync = sincronizar_memoria_incremental(CodificadorZeroVRAM(), str(ruta_segura), memoria_path)
                    texto = f"[Modo Zero-VRAM · 0 MB GPU] Sincronizadas {len(sync['docs'])} unidades ({sync['stats']})."
            except ValueError as e:
                texto = str(e)
        else:
            try:
                out = _post("/api/comparar", {"pregunta": args["pregunta"], "top_k": args.get("top_k", 3), "sintetizar": False})
                hallazgos = "\n".join(f"- #{h['indice']}: {h['texto']}" for h in out["neuralese"]["hallazgos"])
                texto = f"Latencia: {out['neuralese']['ms']} ms | Ahorro tokens: {out['ahorro_tokens_pct']}%\n{hallazgos}"
            except Exception:
                texto = _buscar_en_mapa_dormido(args.get("pregunta", ""), top_k=args.get("top_k", 3), memoria_path=memoria_path)
        res = {"content": [{"type": "text", "text": texto}]}
    else:
        if mid is None:
            return None
        res = {}
    return {"jsonrpc": "2.0", "id": mid, "result": res}

def main() -> None:
    for linea in sys.stdin:
        linea = linea.strip()
        if not linea:
            continue
        respuesta = procesar_mensaje_mcp(json.loads(linea))
        if respuesta is not None:
            sys.stdout.write(json.dumps(respuesta) + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
