import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SustratoVivoONPv3

def leer_sensor_rtx5070ti() -> dict[str, float]:
    """Lee telemetria real de la GPU local via nvidia-smi (0 MB VRAM)."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ],
        stderr=subprocess.DEVNULL,
        timeout=2.0,
        text=True,
    ).strip().splitlines()[0]
    p = [float(x.strip()) for x in out.split(",")]
    return {
        "gpu_uso": p[0],
        "gpu_temp": p[1],
        "vram_usada_gb": round(p[2] / 1024.0, 3),
        "vram_total_gb": round(p[3] / 1024.0, 3),
        "power_w": p[4],
    }

def normalizar_a_4_canales(s: dict[str, float], dt_ms: float) -> list[float]:
    c0_vram = max(0.0, min(1.0, s["vram_usada_gb"] / max(1.0, s["vram_total_gb"])))
    c1_temp = max(0.0, min(1.0, s["gpu_temp"] / 100.0))
    c2_power = max(0.0, min(1.0, s["power_w"] / 300.0))
    c3_lat = max(0.05, min(1.0, dt_ms / 100.0))
    return [c0_vram, c1_temp, c2_power, c3_lat]

def main() -> None:
    sustrato = SustratoVivoONPv3.cargar(SUSTRATO_TEL_DEFAULT)
    lecturas = []
    print("=== CAPTURANDO TELEMETRIA REAL EN VIVO (RTX 5070 Ti, 40 muestras @ 150ms) ===")
    for i in range(40):
        t0 = time.perf_counter()
        raw = leer_sensor_rtx5070ti()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vec4 = normalizar_a_4_canales(raw, dt_ms)
        lecturas.append({"paso": i, "raw": raw, "vec4": vec4})
        time.sleep(0.15)

    # Construir 25 ventanas deslizantes reales de 16 pasos (dim_in = 64)
    ventanas = []
    for inicio in range(len(lecturas) - 15):
        v64 = [x for step in lecturas[inicio : inicio + 16] for x in step["vec4"]]
        ventanas.append(v64)

    latencias, estados, acciones, confianzas = [], {}, {}, []
    for v64 in ventanas:
        r = sustrato.inferir_continuo(v64, actualizar_memoria=False)
        latencias.append(float(r["latencia_ms"]))
        est = str(r["estado"])
        estados[est] = estados.get(est, 0) + 1
        acc = str(r.get("accion_recomendada", r.get("tipo_rechazo", "N/A")))
        acciones[acc] = acciones.get(acc, 0) + 1
        confianzas.append(float(r.get("confianza_cuenca", 0.0)))

    destino = ROOT / "artifacts" / "trazas_reales_rtx5070ti.json"
    destino.write_text(
        json.dumps(
            {
                "gpu": "NVIDIA GeForce RTX 5070 Ti 16GB",
                "num_lecturas_crudas": len(lecturas),
                "num_ventanas_64d": len(ventanas),
                "estados": estados,
                "acciones": acciones,
                "latencia_p50_ms": round(float(np.percentile(latencias, 50)), 3),
                "latencia_p95_ms": round(float(np.percentile(latencias, 95)), 3),
                "confianza_media": round(float(np.mean(confianzas)), 4),
                "muestra_inicial_raw": lecturas[0]["raw"],
                "muestra_final_raw": lecturas[-1]["raw"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"  Lectura GPU inicial: {lecturas[0]['raw']}")
    print(f"  Ventanas reales evaluadas (64D): {len(ventanas)}")
    print(f"  Estados ONP-v3: {estados}")
    print(f"  Acciones detectadas: {acciones}")
    print(f"  Latencia real CPU: P50={np.percentile(latencias, 50):.2f}ms | P95={np.percentile(latencias, 95):.2f}ms | Confianza media={np.mean(confianzas):.4f}")
    print(f"  [OK] Trazas guardadas en {destino}")

if __name__ == "__main__":
    main()
