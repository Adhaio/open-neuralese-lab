import json, sys, urllib.request
from pathlib import Path
import torch
from src.adapters.codigo import AdaptadorCodigo
from src.neuralese_engine import MEMORIA_PATH_DEFAULT, _puntuacion_lexica_exacta
from src.sync_memoria import sincronizar_memoria_incremental
from src.onp_bridge import ONPBridge, CodificadorZeroVRAM

BASE_URL = "http://127.0.0.1:8010"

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

TOOLS = [
    {"name": "neuralese_indexar_repo", "description": "Indexa un repositorio de codigo Python en memoria latente (0 tokens, con fallback incremental Zero-VRAM si el servidor esta dormido).", "inputSchema": {"type": "object", "properties": {"ruta": {"type": "string"}}, "required": ["ruta"]}},
    {"name": "neuralese_buscar_codigo", "description": "Localiza archivos, funciones y lineas exactas (<200ms, ahorro >99% tokens) incluso con el servidor dormido.", "inputSchema": {"type": "object", "properties": {"pregunta": {"type": "string"}, "top_k": {"type": "integer", "default": 3}}, "required": ["pregunta"]}},
    {"name": "neuralese_inspeccionar_cartucho", "description": "Audita metadatos, peso en KB y certificacion ONP-v1.0 (>=0.75) de un cartucho .pt con 0 MB VRAM.", "inputSchema": {"type": "object", "properties": {"ruta_cartucho": {"type": "string"}}, "required": ["ruta_cartucho"]}},
]

def procesar_mensaje_mcp(msg: dict, memoria_path: Path = MEMORIA_PATH_DEFAULT) -> dict | None:
    mid, metodo = msg.get("id"), msg.get("method", "")
    if metodo == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "neuralese-mcp", "version": "1.2.0"}}
    elif metodo == "tools/list":
        res = {"tools": TOOLS}
    elif metodo == "tools/call":
        nombre, args = msg["params"]["name"], msg["params"].get("arguments", {})
        if nombre == "neuralese_inspeccionar_cartucho":
            try:
                meta = ONPBridge.inspeccionar_cartucho(args["ruta_cartucho"])
                texto = json.dumps(meta, ensure_ascii=False)
            except Exception as e:
                texto = f"Error inspeccionando cartucho: {e}"
        elif nombre == "neuralese_indexar_repo":
            try:
                out = _post("/api/indexar-repo", {"ruta": args["ruta"]})
                texto = f"Indexadas {out['total_docs']} unidades en {out['tiempo_ms']} ms ({out['memoria_kb']} KB)."
            except Exception:
                sync = sincronizar_memoria_incremental(CodificadorZeroVRAM(), args["ruta"], memoria_path)
                texto = f"[Modo Zero-VRAM · 0 MB GPU] Sincronizadas {len(sync['docs'])} unidades ({sync['stats']})."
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
