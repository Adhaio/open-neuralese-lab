import json
import sys
import urllib.request

def main():
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return
    tool_input = payload.get("tool_input", {})
    patron = tool_input.get("pattern") or tool_input.get("query") or ""
    if not patron or len(patron) < 3:
        return

    try:
        req = urllib.request.Request(
            "http://127.0.0",
            data=json.dumps({"pregunta": f"Locate code or logic related to: {patron}", "top_k": 3, "sintetizar": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hallazgos = data.get("neuralese", {}).get("hallazgos", [])
        if hallazgos:
            pistas = "\n".join(f"  * #{h['indice']}: {h['texto']}" for h in hallazgos)
            aviso = (
                f"[Neuralese Pre-Grep · {data['neuralese']['ms']} ms · Ahorro {data['ahorro_tokens_pct']}% tokens]\n"
                f"Coincidencias latentes más probables antes de escanear archivos:\n{pistas}"
            )
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "additionalContext": aviso,
                }
            }))
    except Exception:
        pass

if __name__ == "__main__":
    main()
