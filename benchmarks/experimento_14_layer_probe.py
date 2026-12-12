import os
import sys
from pathlib import Path
import torch

os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.neuralese_engine import MotorNeuralese
from src.layer_probe import LayerProbe

def main():
    print("=== EXPERIMENTO 14: Sonda de Profundidad Relativa y Geometria RMS (LayerProbe ONP-v2) ===")
    motor = MotorNeuralese()
    ids = motor.tokenizer("Diagnosticando arquitectura interna del espacio latente.", return_tensors="pt")["input_ids"].to(motor.device)

    perfil = LayerProbe.sondar_modelo(
        motor.model,
        entrada_dummy={"input_ids": ids, "num_steps": 8},
        inicio_ratio=0.12,
        corte_ratio=0.70,
        presion_relativa=0.15,
    )

    print(f"\nArquitectura detectada: {perfil.arquitectura}")
    print(f"Total bloques/capas:    {perfil.total_capas}")
    print(f"Hidden Size:            {perfil.hidden_size}")
    print(f"Ventana ONP-v2:         capa_inicio={perfil.capa_inicio} ({perfil.inicio_ratio*100:.0f}%) -> capa_corte={perfil.capa_corte} ({perfil.corte_ratio*100:.0f}%)")
    print(f"Escala RMS recomendada: {perfil.escala_inyeccion_recomendada}")
    print("\nMapa RMS real del residual stream por bloque:")
    for idx, rms in sorted(perfil.rms_por_capa.items()):
        marca = " <-- INICIO ONP-v2" if idx == perfil.capa_inicio else (" <-- CORTE ONP-v2" if idx == perfil.capa_corte else "")
        print(f"  Bloque {idx:02d}: RMS = {rms:.6f}{marca}")

if __name__ == "__main__":
    main()
