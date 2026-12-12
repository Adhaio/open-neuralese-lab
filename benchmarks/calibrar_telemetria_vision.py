import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.neuralese_engine import MotorNeuralese
from src.adapters.telemetria import ProyectorTelemetria
from src.adapters.vision import ProyectorVision
from src.calibrador_cartuchos import CalibradorCartuchos

def construir_dataset_telemetria(muestras_por_clase: int = 12):
    """Genera series temporales [N, 16, 4] (VRAM%, TempC, ConsumoW, LatenciaMs) con ruido realista."""
    regimenes = [
        ("Sistema en reposo, VRAM baja, temperatura estable 38C, consumo minimo", [0.15, 0.35, 0.12, 0.08]),
        ("Inferencia ligera en curso, carga moderada de VRAM y temperatura 52C", [0.45, 0.50, 0.48, 0.25]),
        ("Saturacion critica de VRAM al 96%, riesgo de OOM en GPU", [0.96, 0.72, 0.85, 0.78]),
        ("Sobrecalentamiento termico 89C, activando thermal throttling de relojes", [0.70, 0.94, 0.91, 0.82]),
        ("Caida brusca de voltaje y consumo energetico anomalo en rail PCIe", [0.55, 0.62, 0.18, 0.90]),
        ("Pico sostenido de latencia de red y cuello de botella en transferencia host-device", [0.40, 0.48, 0.42, 0.95]),
        ("Compilacion y carga masiva de tensores bfloat16 a maxima potencia", [0.84, 0.76, 0.96, 0.35]),
        ("Recuperacion post-carga, descenso progresivo de temperatura y liberacion de memoria", [0.30, 0.58, 0.25, 0.15]),
    ]
    xs, textos = [], []
    t = torch.linspace(0, 1, 16).unsqueeze(1)
    for desc, base in regimenes:
        base_t = torch.tensor(base, dtype=torch.float32)
        for _ in range(muestras_por_clase):
            ruido = torch.randn(16, 4) * 0.035
            tendencia = (t - 0.5) * torch.randn(1, 4) * 0.05
            serie = torch.clamp(base_t + ruido + tendencia, 0.0, 1.0)
            xs.append(serie)
            textos.append(desc)
    return torch.stack(xs, dim=0), textos

def construir_dataset_vision(muestras_por_clase: int = 12):
    """Genera tensores visuales [N, 3, 32, 32] representativos de estados de interfaz/pantalla."""
    escenas = [
        ("Pantalla oscura de terminal de comandos con texto verde activo", [0.08, 0.75, 0.18]),
        ("Alerta critica roja en panel de monitoreo de sistema", [0.92, 0.12, 0.12]),
        ("Editor de codigo fuente con sintaxis resaltada en tonos azules", [0.15, 0.32, 0.85]),
        ("Ventana blanca limpia de documentacion tecnica o navegador", [0.92, 0.92, 0.94]),
        ("Grafica de telemetria amarilla advirtiendo umbral de temperatura", [0.90, 0.78, 0.10]),
        ("Pantalla bloqueada o en espera con brillo minimo", [0.05, 0.05, 0.07]),
        ("Interfaz HUD estilo Strata en tonos cian y purpura", [0.22, 0.82, 0.88]),
        ("Error de renderizado o ruido visual de alta frecuencia", [0.65, 0.20, 0.70]),
    ]
    xs, textos = [], []
    for desc, rgb in escenas:
        color = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
        for _ in range(muestras_por_clase):
            img = color.expand(3, 32, 32).clone()
            # Patron espacial caracteristico + variacion de brillo/ruido
            img[:, 4:28:4, :] *= 0.75
            img = torch.clamp(img + torch.randn(3, 32, 32) * 0.05, 0.0, 1.0)
            xs.append(img)
            textos.append(desc)
    return torch.stack(xs, dim=0), textos

def main():
    torch.manual_seed(42)
    print("=== Calibracion Profunda de Cartuchos ONP-v1.0 (> 0.75) ===")
    motor = MotorNeuralese()

    # 1. Cartucho Telemetria
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=12)
    cal_tel = CalibradorCartuchos(motor, ProyectorTelemetria())
    res_tel = cal_tel.entrenar_cartucho(x_tel, txt_tel, epochs=220, lr=2e-3, val_ratio=0.2)
    ruta_tel = cal_tel.exportar_cartucho(ROOT / "artifacts" / "cartucho_telemetria_v1.pt", modalidad="telemetria")
    print(f"[Telemetria] Train: {res_tel['alineacion_train']} | Val: {res_tel['alineacion_val']} | Certificado ONP (>0.75): {res_tel['certificado_onp']} -> {ruta_tel}")

    # 2. Cartucho Vision
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=12)
    cal_vis = CalibradorCartuchos(motor, ProyectorVision())
    res_vis = cal_vis.entrenar_cartucho(x_vis, txt_vis, epochs=220, lr=2e-3, val_ratio=0.2)
    ruta_vis = cal_vis.exportar_cartucho(ROOT / "artifacts" / "cartucho_vision_v1.pt", modalidad="vision")
    print(f"[Vision]     Train: {res_vis['alineacion_train']} | Val: {res_vis['alineacion_val']} | Certificado ONP (>0.75): {res_vis['certificado_onp']} -> {ruta_vis}")

if __name__ == "__main__":
    main()
