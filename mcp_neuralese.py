import json
import sys
import urllib.request

BASE_URL = "http://127.0.0.1:8010"

def _post(ruta: str, datos: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{ruta}",
        data=json.dumps(datos).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

TOOLS = [
    {
        "name": "neuralese_indexar_repo",
        "description": "Indexa un repositorio de código Python en memoria latente (0 tokens) para búsquedas instantáneas.",
        "inputSchema": {
            "type": "object",
            "properties": {"ruta": {"type": "string", "description": "Ruta absoluta de la carpeta del proyecto"}},
            "required": ["ruta"],
        },
    },
    {
        "name": "neuralese_buscar_codigo",
        "description": "Localiza archivos, funciones y líneas exactas en espacio latente (<250ms, ahorro >99% tokens) antes de leer archivos.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pregunta": {"type": "string", "description": "Qué lógica, función o error buscas (preferiblemente en inglés técnico)"},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["pregunta"],
        },
    },
]

for linea in sys.stdin:
    linea = linea.strip()
    if not linea:
        continue
    msg = json.loads(linea)
    mid = msg.get("id")
    metodo = msg.get("method", "")

    if metodo == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "neuralese-mcp", "version": "1.0.0"}}
    elif metodo == "tools/list":
        res = {"tools": TOOLS}
    elif metodo == "tools/call":
        nombre = msg["params"]["name"]
        args = msg["params"].get("arguments", {})
        try:
            if nombre == "neuralese_indexar_repo":
                out = _post("/api/indexar-repo", {"ruta": args["ruta"]})
                texto = f"Indexadas {out['total_docs']} unidades en {out['tiempo_ms']} ms ({out['memoria_kb']} KB)."
            else:
                out = _post("/api/comparar", {"pregunta": args["pregunta"], "top_k": args.get("top_k", 3), "sintetizar": False})
                hallazgos = "\n".join(f"- #{h['indice']}: {h['texto']}" for h in out["neuralese"]["hallazgos"])
                texto = f"Latencia: {out['neuralese']['ms']} ms | Ahorro tokens: {out['ahorro_tokens_pct']}%\n{hallazgos}"
            res = {"content": [{"type": "text", "text": texto}]}
        except Exception as e:
            res = {"content": [{"type": "text", "text": f"Error conectando con Neuralese (127.0.0.1:8010): {e}"}], "isError": True}
    else:
        if mid is None:
            continue
        res = {}

    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
    sys.stdout.flush()
