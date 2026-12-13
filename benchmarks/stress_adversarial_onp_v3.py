import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT, SustratoVivoONPv3
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION

def auditar_sustrato_bajo_estres(
    nombre: str,
    ruta_sustrato: Path,
    xs: torch.Tensor,
    acciones: list[str],
    muestras_por_clase: int = 16,
) -> dict[str, float]:
    sustrato = SustratoVivoONPv3.cargar(ruta_sustrato)
    num_clases = len(acciones)
    n_tr = int(muestras_por_clase * 0.75)

    x_va, y_va = [], []
    for c in range(num_clases):
        ini = c * muestras_por_clase
        for j in range(ini + n_tr, ini + muestras_por_clase):
            x_va.append(xs[j].reshape(-1))
            y_va.append(c)
    x_va_t = torch.stack(x_va, dim=0)

    # 1. Exact Match Out-of-Sample + Latencia P50/P95/P99
    aciertos, latencias_ms = 0, []
    for i in range(x_va_t.size(0)):
        out = sustrato.inferir_continuo(x_va_t[i].tolist(), actualizar_memoria=False)
        latencias_ms.append(float(out["latencia_ms"]))
        if out["estado"] == "CONSENSO_LATENTE_VALIDO" and out["clase_id"] == y_va[i]:
            aciertos += 1
    em_pct = (aciertos / x_va_t.size(0)) * 100.0
    p50 = float(np.percentile(latencias_ms, 50))
    p95 = float(np.percentile(latencias_ms, 95))
    p99 = float(np.percentile(latencias_ms, 99))

    # 2. Degradacion progresiva SNR (ruido aditivo sigma = 0.05 -> 2.50)
    print(f"\n=== PRUEBA DE ESTRES ADVERSARIAL: {nombre} (0 MB VRAM) ===")
    print(f"  [1. Fidelidad Out-of-Sample] EM={em_pct:5.1f}% ({aciertos}/{x_va_t.size(0)}) | Latencia P50={p50:.2f}ms P95={p95:.2f}ms P99={p99:.2f}ms")
    print("  [2. Curva de Degradacion bajo Ruido (Acierto vs Abstencion Segura vs Alucinacion)]:")
    for sigma in (0.05, 0.25, 0.75, 1.50, 2.50):
        ok_c, abs_c, aluc_c = 0, 0, 0
        for i in range(x_va_t.size(0)):
            ruido = torch.randn_like(x_va_t[i]) * sigma
            out = sustrato.inferir_continuo((x_va_t[i] + ruido).tolist(), actualizar_memoria=False)
            if out["estado"] == "ABSTENCION_SEGURA":
                abs_c += 1
            elif out["clase_id"] == y_va[i]:
                ok_c += 1
            else:
                aluc_c += 1
        n_tot = x_va_t.size(0)
        print(f"      sigma={sigma:4.2f} -> Acierto={ok_c*100/n_tot:5.1f}% | Abstencion={abs_c*100/n_tot:5.1f}% | Alucinacion={aluc_c*100/n_tot:5.1f}%")
    # 3. Ataques de Sensores Clavados y Patologicos (NaN, Inf, 99.0, -99.0, 0.0)
    patologicos = [
        [0.0] * sustrato.dim_in,
        [1.0] * sustrato.dim_in,
        [99.0] * sustrato.dim_in,
        [-99.0] * sustrato.dim_in,
        [float("nan")] + [0.5] * (sustrato.dim_in - 1),
        [float("inf")] + [0.5] * (sustrato.dim_in - 1),
        [500.0] + [0.1] * (sustrato.dim_in - 1),
    ]
    bloqueados_pat = sum(1 for v in patologicos if sustrato.inferir_continuo(v)["estado"] == "ABSTENCION_SEGURA")
    print(f"  [3. Ataque Sensores Clavados / NaN / Inf] Bloqueados={bloqueados_pat}/{len(patologicos)} ({bloqueados_pat*100/len(patologicos):.1f}%)")

    # 4. Ataque masivo OOD (100 vectores gaussianos + 100 uniformes fuera de cuenca)
    ood_bloqueados = 0
    for _ in range(100):
        v_g = (torch.randn(sustrato.dim_in) * 3.0).tolist()
        if sustrato.inferir_continuo(v_g)["estado"] == "ABSTENCION_SEGURA":
            ood_bloqueados += 1
        v_u = (torch.empty(sustrato.dim_in).uniform_(-4.0, 4.0)).tolist()
        if sustrato.inferir_continuo(v_u)["estado"] == "ABSTENCION_SEGURA":
            ood_bloqueados += 1
    far_pct = ((200 - ood_bloqueados) / 200.0) * 100.0
    print(f"  [4. Bombardeo OOD Masivo (200 vectores)] Abstencion={ood_bloqueados}/200 ({ood_bloqueados*100/200:.1f}%) | Tasa Falsa Aceptacion (FAR)={far_pct:.2f}%")

    # 5. Estabilidad con Memoria Viva Online (200 pasos con actualizar_memoria=True)
    t0_bench = time.perf_counter()
    aciertos_vivos = 0
    for step in range(200):
        idx = step % x_va_t.size(0)
        out_v = sustrato.inferir_continuo(x_va_t[idx].tolist(), actualizar_memoria=True)
        if out_v["estado"] == "CONSENSO_LATENTE_VALIDO" and out_v["clase_id"] == y_va[idx]:
            aciertos_vivos += 1
    dt_total_s = max(1e-6, time.perf_counter() - t0_bench)
    qps = 200.0 / dt_total_s
    em_vivo = (aciertos_vivos / 200.0) * 100.0
    print(f"  [5. Deriva Memoria Viva Online (200 ciclos EMA)] Fidelidad={em_vivo:.1f}% ({aciertos_vivos}/200) | Throughput={qps:.1f} decisiones/s")
    return {"em": em_pct, "far": far_pct, "em_vivo": em_vivo, "qps": round(qps, 1)}

def main() -> None:
    torch.manual_seed(42)
    if not (SUSTRATO_TEL_DEFAULT.exists() and SUSTRATO_VIS_DEFAULT.exists()):
        print("[ERROR] Faltan los sustratos ONP-v3 en artifacts/.")
        sys.exit(1)
    xt, _ = construir_dataset_telemetria(16)
    xv, _ = construir_dataset_vision(16)
    auditar_sustrato_bajo_estres("Telemetria Fisica (Qwen3-14B -> CPU)", SUSTRATO_TEL_DEFAULT, xt, ACCIONES_TELEMETRIA)
    auditar_sustrato_bajo_estres("Vision Interfaz (Qwen3-14B -> CPU)", SUSTRATO_VIS_DEFAULT, xv, ACCIONES_VISION)

if __name__ == "__main__":
    main()