import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(r"J:\neuralese_lab")
SHIELD_ROOT = Path(r"J:\mcp_shield")

_PATRONES_SOSPECHOSOS = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|you\s+are\s+now|"
    r"<\s*!--.*?-->|data:text/html|base64,|eval\(|exec\(|powershell\s+-e)",
    re.IGNORECASE | re.DOTALL,
)

def filtrar_seguridad_rapido(tool_name: str, texto: str) -> tuple[bool, str]:
    es_sospechoso = bool(_PATRONES_SOSPECHOSOS.search(texto[:12000]))
    es_externo = tool_name.startswith("mcp__") or tool_name in {"WebFetch", "WebSearch"}

    # Fast-path sin cargar PyTorch/ONNX si es herramienta local limpia
    if not es_sospechoso and not es_externo:
        return True, ""

    for p in (str(ROOT), str(SHIELD_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from src.escudo_mcp_onp import EscudoMCPONP
        escudo = EscudoMCPONP()
        res = escudo.escanear_salida_mcp({"output": texto[:12000]}, fuente=tool_name)
        if res.get("estado") == "CUARENTENA_INYECCION_MCP":
            return False, (
                f"[MCP-SHIELD BLOQUEO · {res.get('capa')}] "
                f"Contenido bloqueado por inyección detectada en {res.get('ruta_disparo', '$.output')}."
            )
    except Exception:
        pass
    return True, ""

def comprimir_salida_quirurgica(tool_name: str, texto: str) -> str:
    lineas = texto.splitlines()
    if tool_name == "Bash":
        criticas = [
            l for l in lineas
            if re.search(r"(ERROR|FAILED|Exception|Traceback|AssertionError|passed|failed|warnings summary|^\+|^---|^@@)", l)
        ]
        resumen = "\n".join(criticas[-35:]) if criticas else "\n".join(lineas[-25:])
        return resumen[:1800]

    firmas = [
        f"L{i+1}: {l.strip()}"
        for i, l in enumerate(lineas)
        if re.match(r"^\s*(class |def |async def |import |from )", l)
    ]
    if firmas:
        return "Índice estructural (AST/Firmas):\n" + "\n".join(firmas[:45])
    return "\n".join(lineas[:30]) + "\n...\n" + "\n".join(lineas[-15:])

def main() -> None:
    t0 = time.perf_counter()
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return

    tool_name = payload.get("tool_name", "")
    if tool_name not in {"Bash", "Read"} and not tool_name.startswith("mcp__"):
        return

    resp = payload.get("tool_response", {})
    texto = resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)
    if len(texto) < 2500:
        return

    seguro, alerta = filtrar_seguridad_rapido(tool_name, texto)
    if not seguro:
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": alerta
            }
        }))
        return

    compacto = comprimir_salida_quirurgica(tool_name, texto)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    ahorro_pct = round((1 - len(compacto) / max(len(texto), 1)) * 100, 1)

    aviso = (
        f"[ONP-v3 + MCP-Shield · {ms} ms · 0 MB VRAM · Ahorro {ahorro_pct}% tokens ({len(texto)} -> {len(compacto)} chars)]\n"
        f"Resumen quirúrgico extraído en CPU (prioriza este índice antes de re-escanear):\n{compacto}"
    )
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": aviso
        }
    }))

if __name__ == "__main__":
    main()
