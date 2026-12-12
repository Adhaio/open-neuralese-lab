import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import random
import time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

def generar_dataset_logico(n_muestras=100, seed=42):
    """Genera escenarios aleatorios con reglas causales y deducción directa/inversa."""
    rng = random.Random(seed)
    datos = []
    for _ in range(n_muestras):
        a_fail = rng.choice([0, 1])
        c_restart = rng.choice([0, 1])
        link_sat = rng.choice([0, 1])

        # Reglas causales reales:
        # 1) A_fail -> B_overload
        b_overload = 1 if a_fail else rng.choice([0, 1])
        # 2) B_overload OR C_restart -> D_safe
        d_safe = 1 if (b_overload or c_restart) else 0
        # 3) Latency_high <-> (A_fail OR C_restart OR Link_sat)
        lat_high = 1 if (a_fail or c_restart or link_sat) else 0

        texto = (
            f"Rules: A_fail->B_overload; (B_overload OR C_restart)->D_safe; "
            f"Latency_high iff (A_fail OR C_restart OR Link_sat). "
            f"Observed: D_safe={d_safe}, Latency_high={lat_high}, B_overload={b_overload}."
        )
        # Objetivo: inferir las causas ocultas [A_fail, C_restart, Link_sat]
        etiqueta = torch.tensor([float(a_fail), float(c_restart), float(link_sat)])
        datos.append((texto, etiqueta))
    return datos

class PuenteNeuralese(nn.Module):
    """Decodificador ligero que traduce el vector latente puro de Huginn (5280d) a estados lógicos."""
    def __init__(self, dim_in: int, dim_out: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, dim_out),
        )

    def forward(self, z):
        return self.net(z)

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    dataset = generar_dataset_logico(n_muestras=100, seed=42)
    print("Extrayendo vectores de pensamiento latente puro (16 vueltas, 0 tokens emitidos) para 100 escenarios...")

    t0 = time.perf_counter()
    vectores, etiquetas = [], []
    with torch.no_grad():
        for texto, y in dataset:
            ids = tokenizer(texto, return_tensors="pt").to("cuda")["input_ids"]
            out = model(ids, num_steps=16)
            # Vector latente del último token tras 16 iteraciones recurrentes
            z = out.latent_states[:, -1, :].float().squeeze(0)
            vectores.append(z)
            etiquetas.append(y.to("cuda"))

    X = torch.stack(vectores)  # [100, 5280]
    Y = torch.stack(etiquetas) # [100, 3]
    dt_ext = time.perf_counter() - t0
    print(f"100 pensamientos latentes extraídos en {dt_ext:.1f}s ({dt_ext*10:.0f} ms/escenario) | Dimensión Neuralese: {X.shape[1]}\n")

    # Split 80 train / 20 test (escenarios nunca vistos)
    X_train, Y_train = X[:80], Y[:80]
    X_test, Y_test = X[80:], Y[80:]

    puente = PuenteNeuralese(dim_in=X.shape[1], dim_out=3).to("cuda")
    opt = torch.optim.AdamW(puente.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    t_train = time.perf_counter()
    for epoca in range(120):
        puente.train()
        opt.zero_grad()
        logits = puente(X_train)
        loss = loss_fn(logits, Y_train)
        loss.backward()
        opt.step()

    puente.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(puente(X_test)) > 0.5).float()
        exactitud_por_var = (preds == Y_test).float().mean(dim=0) * 100
        exactitud_global = (preds == Y_test).float().mean().item() * 100

    print(f"Puente Neuralese entrenado en {(time.perf_counter() - t_train)*1000:.0f} ms!")
    print(f"Precisión leyendo PENSAMIENTO LATENTE PURO (sin generar 1 solo token):")
    print(f"  - A_fail:    {exactitud_por_var[0]:.1f}%")
    print(f"  - C_restart: {exactitud_por_var[1]:.1f}%")
    print(f"  - Link_sat:  {exactitud_por_var[2]:.1f}%")
    print(f"  -> GLOBAL:   {exactitud_global:.1f}% (vs 50.0% azar)")

if __name__ == "__main__":
    main()
