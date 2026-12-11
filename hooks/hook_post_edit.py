import json
import os
import sys
import urllib.request
from pathlib import Path

def main():
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:
        return
    ruta_archivo = payload.get("tool_input", {}).get("file_path", "")
    if not ruta_archivo or Path(ruta_archivo).suffix.lower() not in {".py", ".md", ".txt"}:
        return
    raiz = os.getcwd()
    try:
        req = urllib.request.Request(
            "http://127.0.0",
            data=json.dumps({"ruta": raiz}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=1.5).close()
    except Exception:
        pass

if __name__ == "__main__":
    main()
