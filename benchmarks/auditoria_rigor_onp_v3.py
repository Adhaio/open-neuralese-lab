import hashlib
import math
import platform
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT, SustratoVivoONPv3
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION


def wilson_ci_95(aciertos: int, n: int) -> tuple[float, float]:
    """Calcula el intervalo de confianza de Wilson al 95% (z = 1.959964)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = aciertos / n
    denom = 1.0 + (z * z) / n
    centro = p + (z * z) / (2.0 * n)
    margen = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    low = max(0.0, (centro - margen) / denom) * 100.0
    high = min(1.0, (centro + margen) / denom) * 100.0
    return (round(low, 2), round(high, 2))


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


def inspeccionar_anatomia_pt(ruta: Path) -> dict[str, object]:
    size_mb = ruta.stat().st_size / (1024.0 * 1024.0)
    data = torch.load(ruta, map_location="cpu", weights_only=True)
    desglose_mb: dict[str, float] = {}

    def sumar_tensores(obj: object) -> int:
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if isinstance(obj, dict):
            return sum(sumar_tensores(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(sumar_tensores(v) for v in obj)
        return 0

    for k, v in data.items():
        bytes_k = sumar_tensores(v)
        if bytes_k > 0:
            desglose_mb[k] = round(bytes_k / (1024.0 * 1024.0), 3)

    return {
        "archivo": str(ruta.as_posix()),
        "size_mb": round(size_mb, 2),
        "sha256": sha256_archivo(ruta),
        "dim_in": int(data["dim_in"]),
        "hidden_size": int(data["hidden_size"]),
        "umbral_sim_cuenca": round(float(data["umbral_sim_cuenca"]), 4),
        "umbral_energia_min": round(float(data["umbral_energia_min"]), 4),
        "umbral_energia_max": round(float(data["umbral_energia_max"]), 4),
        "desglose_mb": desglose_mb,
    }


def evaluar_split_y_sensibilidad(
    nombre: str,
    ruta_sustrato: Path,
    builder_fn,
    acciones: list[str],
    n_cal_por_clase: int = 16,
    n_test_por_clase: int = 32,
) -> None:
    sustrato = SustratoVivoONPv3.cargar(ruta_sustrato)
    num_clases = len(acciones)
    # Construimos un pool amplio con semilla fija: [0..11] fueron train original,
    # [12..27] -> D_cal (16 * 8 = 128), [28..59] -> D_test ciego (32 * 8 = 256).
    n_total_clase = 12 + n_cal_por_clase + n_test_por_clase
    xs, _ = builder_fn(n_total_clase)

    x_cal, y_cal, x_test, y_test = [], [], [], []
    for c in range(num_clases):
        ini = c * n_total_clase
        for j in range(ini + 12, ini + 12 + n_cal_por_clase):
            x_cal.append(xs[j].reshape(-1))
            y_cal.append(c)
        for j in range(ini + 12 + n_cal_por_clase, ini + n_total_clase):
            x_test.append(xs[j].reshape(-1))
            y_test.append(c)

    # 1. Evaluacion principal en D_test (N = 256 por dominio)
    aciertos_test, latencias = 0, []
    for x_i, y_i in zip(x_test, y_test):
        out = sustrato.inferir_continuo(x_i.tolist(), actualizar_memoria=False)
        latencias.append(float(out["latencia_ms"]))
        if out["estado"] == "CONSENSO_LATENTE_VALIDO" and out["clase_id"] == y_i:
            aciertos_test += 1

    n_test = len(y_test)
    em_test = (aciertos_test / n_test) * 100.0
    ic_low, ic_high = wilson_ci_95(aciertos_test, n_test)
    p50 = float(np.percentile(latencias, 50))
    p95 = float(np.percentile(latencias, 95))

    print(f"\n=== VALIDACION ESTADISTICA AMPLIADA: {nombre} ===")
    print(
        f"  D_test (N={n_test}, {n_test_por_clase}/clase): "
        f"EM = {em_test:.2f}% ({aciertos_test}/{n_test}) | "
        f"IC 95% Wilson = [{ic_low:.2f}%, {ic_high:.2f}%] | "
        f"P50={p50:.2f}ms P95={p95:.2f}ms"
    )

    # 2. Barrido de sensibilidad de umbral_sim_cuenca en D_cal vs D_test + OOD (N=256)
    ood_pool = [
        (torch.randn(sustrato.dim_in) * 3.0).tolist() if idx % 2 == 0
        else torch.empty(sustrato.dim_in).uniform_(-4.0, 4.0).tolist()
        for idx in range(256)
    ]
    umbral_orig = sustrato.umbral_sim_cuenca
    print(f"  Sensibilidad de umbral OOD (calibrado={umbral_orig:.3f}) | Split disjunto D_cal (N={len(y_cal)}) vs D_test (N={n_test}):")
    for delta in (-0.08, -0.04, 0.0, +0.04, +0.08):
        u_eval = round(max(0.05, min(0.95, umbral_orig + delta)), 3)
        sustrato.umbral_sim_cuenca = u_eval

        ok_cal = sum(
            1 for x_i, y_i in zip(x_cal, y_cal)
            if (r := sustrato.inferir_continuo(x_i.tolist()))["estado"] == "CONSENSO_LATENTE_VALIDO" and r["clase_id"] == y_i
        )
        ok_tst = sum(
            1 for x_i, y_i in zip(x_test, y_test)
            if (r := sustrato.inferir_continuo(x_i.tolist()))["estado"] == "CONSENSO_LATENTE_VALIDO" and r["clase_id"] == y_i
        )
        fa_ood = sum(
            1 for v_ood in ood_pool
            if sustrato.inferir_continuo(v_ood)["estado"] != "ABSTENCION_SEGURA"
        )
        marca = " <-- ACTIVO" if delta == 0.0 else ""
        print(
            f"    umbral={u_eval:.3f} -> "
            f"EM_cal={ok_cal*100/len(y_cal):5.1f}% | "
            f"EM_test={ok_tst*100/n_test:5.1f}% | "
            f"FAR_OOD={fa_ood*100/len(ood_pool):4.2f}%{marca}"
        )
    sustrato.umbral_sim_cuenca = umbral_orig


def main() -> None:
    torch.manual_seed(42)
    print("=== ENTORNO Y REPRODUCIBILIDAD (SEED=42) ===")
    print(f"  OS={platform.system()} {platform.release()} | Python={platform.python_version()} | PyTorch={torch.__version__} | NumPy={np.__version__}")

    for ruta in (SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT):
        info = inspeccionar_anatomia_pt(ruta)
        print(f"\n=== ANATOMIA Y CHECKSUM: {info['archivo']} ===")
        print(f"  Tamano en disco: {info['size_mb']} MB (0 MB VRAM) | SHA-256: {info['sha256']}")
        print(f"  Dimensiones: dim_in={info['dim_in']} -> hidden_size={info['hidden_size']}")
        print(f"  Umbrales OOD: sim_min={info['umbral_sim_cuenca']} | energia=[{info['umbral_energia_min']}, {info['umbral_energia_max']}]")
        print(f"  Desglose tensores (MB): {info['desglose_mb']}")

    evaluar_split_y_sensibilidad("Telemetria Fisica", SUSTRATO_TEL_DEFAULT, construir_dataset_telemetria, ACCIONES_TELEMETRIA)
    evaluar_split_y_sensibilidad("Vision Interfaz", SUSTRATO_VIS_DEFAULT, construir_dataset_vision, ACCIONES_VISION)


if __name__ == "__main__":
    main()
