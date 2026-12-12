import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import random
import time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

def generar_dataset_anti_atajos(n_muestras=320, seed=999):
    """Genera grafos lógicos desordenados con distractores donde ninguna palabra clave predice la respuesta."""
    rng = random.Random(seed)
    nodos = ["Alpha", "Beta", "Gamma", "Delta", "Omega", "Sigma", "Kappa"]
    datos = []

    for _ in range(n_muestras):
        # 4 nodos en cadena real + 2 nodos distractores
        sel = rng.sample(nodos, 6)
        v0, v1, v2, v3, d1, d2 = sel

        # Polaridades aleatorias para cada nodo (0=INACTIVE, 1=ACTIVE)
        pol = [rng.choice([0, 1]) for _ in range(4)]
        est = lambda p: "ACTIVE" if p == 1 else "INACTIVE"

        # Cadena causal real de 3 saltos: v0(pol0) -> v1(pol1) -> v2(pol2) -> v3(pol3)
        reglas = [
            f"If {v0} is {est(pol[0])} then {v1} is {est(pol[1])}.",
            f"If {v1} is {est(pol[1])} then {v2} is {est(pol[2])}.",
            f"If {v2} is {est(pol[2])} then {v3} is {est(pol[3])}.",
            # Reglas distractoras que siempre incluyen tanto ACTIVE como INACTIVE
            f"If {d1} is ACTIVE then {d2} is INACTIVE.",
            f"If {d2} is ACTIVE then {d1} is INACTIVE.",
        ]
        rng.shuffle(reglas)

        # Elegimos al azar si la cadena se cumple (etiqueta=1) o se rompe / pregunta por un estado falso (etiqueta=0)
        es_verdadero = rng.choice([0, 1])
        estado_preguntado = pol[3] if es_verdadero == 1 else (1 - pol[3])

        texto = (
            "Rules:\n" + "\n".join(f"- {r}" for r in reglas) + "\n"
            f"Given fact: {v0} is {est(pol[0])}.\n"
            f"Question: Must {v3} be {est(estado_preguntado)}?"
        )
        datos.append((texto, float(es_verdadero)))

    return datos

class PuenteNeuralese(nn.Module):
    def __init__(self, dim_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, z):
        return self.net(z).squeeze(-1)

def evaluar_profundidad(model, tokenizer, dataset, num_steps: int):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vectores, etiquetas = [], []
    with torch.no_grad():
        for texto, y in dataset:
            ids = tokenizer(texto, return_tensors="pt").to("cuda")["input_ids"]
            out = model(ids, num_steps=num_steps)
            h = out.latent_states.float()
            z = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)
            vectores.append(z)
            etiquetas.append(y)

    X = torch.stack(vectores)
    Y = torch.tensor(etiquetas, device="cuda")
    torch.cuda.synchronize()
    ms_por_item = ((time.perf_counter() - t0) * 1000) / len(dataset)

    X_train, Y_train = X[:240], Y[:240]
    X_test, Y_test = X[240:], Y[240:]

    puente = PuenteNeuralese(dim_in=X.shape[1]).to("cuda")
    opt = torch.optim.AdamW(puente.parameters(), lr=3e-4, weight_decay=5e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(180):
        puente.train()
        opt.zero_grad()
        loss = loss_fn(puente(X_train), Y_train)
        loss.backward()
        opt.step()

    puente.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(puente(X_test)) > 0.5).float()
        acc = (preds == Y_test).float().mean().item() * 100
    return acc, ms_por_item

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    dataset = generar_dataset_anti_atajos(n_muestras=320, seed=999)
    print("TEST ANTI-ATAJOS (3 saltos desordenados + distractores, 0 tokens generados):\n")

    for pasos in (2, 8, 16, 24):
        acc, ms = evaluar_profundidad(model, tokenizer, dataset, num_steps=pasos)
        print(f"  Bucles latentes: {pasos:02d} | Velocidad: {ms:5.1f} ms/problema | Precisión real: {acc:5.1f}%")

if __name__ == "__main__":
    main()
