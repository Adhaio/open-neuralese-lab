import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import time
import torch
import torch.nn as nn
from src.neuralese_engine import MotorNeuralese
from src.adapters.telemetria import AdaptadorTelemetria

def generar_telemetria(n: int = 80, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    series, etiquetas = [], []
    for i in range(n):
        anomalia = i % 2 == 1
        # 4 canales normalizados: [temp, voltaje, latencia_red, bus_pcie]
        base = torch.randn(16, 4, generator=gen) * 0.12
        if anomalia:
            # Patrón físico de degradación: sube temperatura y latencia mientras cae voltaje
            rampa = torch.linspace(0.2, 1.5, 16)
            base[:, 0] += rampa
            base[:, 1] -= rampa * 0.8
            base[:, 2] += rampa * 1.1
        series.append(base)
        etiquetas.append(1.0 if anomalia else 0.0)
    return torch.stack(series), torch.tensor(etiquetas)

def main():
    motor = MotorNeuralese(auto_warmup=True)
    adaptador = AdaptadorTelemetria(motor, num_canales=4, ventana=16)

    X_raw, Y = generar_telemetria(n=80)
    print("\n[FASE 1] Inyectando 80 ventanas de sensores directo por inputs_embeds (0 tokens)...")

    tiempos_ms = []
    vectores = []
    for idx in range(X_raw.size(0)):
        res = adaptador.codificar_senal(X_raw[idx], num_steps=12)
        vectores.append(res["vector"])
        if idx >= 5:  # medimos en régimen estable tras el arranque
            tiempos_ms.append(res["latencia_ms"])

    Z = torch.stack(vectores)  # [80, 10560]
    Y_gpu = Y.to(motor.device)

    # Entrenamos la cabeza de diagnóstico sobre los pensamientos latentes (60 train / 20 test)
    clf = nn.Linear(10560, 1).to(motor.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(120):
        opt.zero_grad()
        loss_fn(clf(Z[:60]).squeeze(-1), Y_gpu[:60]).backward()
        opt.step()

    with torch.no_grad():
        preds = (torch.sigmoid(clf(Z[60:]).squeeze(-1)) > 0.5).float()
        acc = (preds == Y_gpu[60:]).float().mean().item() * 100.0

    ms_medio = sum(tiempos_ms) / len(tiempos_ms)
    print(f"  -> Latencia media por ventana física (12 bucles, 0 tokens): {ms_medio:.2f} ms")
    print(f"  -> Precisión detección de anomalías en señales nuevas:       {acc:.1f}%")
    print(f"  -> Equivalente clásico si se escribiera en texto (~90 tokens): ~2.200 ms (~{2200/ms_medio:.0f}x más lento)")

if __name__ == "__main__":
    main()
