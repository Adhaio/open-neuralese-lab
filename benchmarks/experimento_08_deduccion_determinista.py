import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import random
import time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

def generar_dataset_deducible(n_muestras=240, seed=123):
    """Genera problemas de deducción lógica de 3 saltos 100% deterministas (modus ponens y modus tollens)."""
    rng = random.Random(seed)
    nodos = ["Alpha", "Beta", "Gamma", "Delta", "Omega"]
    datos = []
    for _ in range(n_muestras):
        vars_sel = rng.sample(nodos, 4)
        v0, v1, v2, v3 = vars_sel
        modo = rng.choice(["ponens", "tollens"])

        if modo == "ponens":
            # Cadena directa: v0=1 -> v1=1 -> v2=1 -> v3=1
            texto = (
                f"Logic chain: If {v0} is ACTIVE then {v1} is ACTIVE. "
                f"If {v1} is ACTIVE then {v2} is ACTIVE. "
                f"If {v2} is ACTIVE then {v3} is ACTIVE. "
                f"Fact: {v0} is ACTIVE. Query: Is {v3} ACTIVE?"
            )
            etiqueta = 1.0
        else:
            # Cadena inversa (modus tollens): v3=0 -> v2=0 -> v1=0 -> v0=0
            texto = (
                f"Logic chain: If {v0} is ACTIVE then {v1} is ACTIVE. "
                f"If {v1} is ACTIVE then {v2} is ACTIVE. "
                f"If {v2} is ACTIVE then {v3} is ACTIVE. "
                f"Fact: {v3} is INACTIVE. Query: Is {v0} ACTIVE?"
            )
            etiqueta = 0.0

        datos.append((texto, etiqueta))
    return datos

class PuenteNeuralese(nn.Module):
    def __init__(self, dim_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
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
            # Combinamos representación global (media) + último token
            z = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0)
            vectores.append(z)
            etiquetas.append(y)

    X = torch.stack(vectores)
    Y = torch.tensor(etiquetas, device="cuda")
    torch.cuda.synchronize()
    ms_por_item = ((time.perf_counter() - t0) * 1000) / len(dataset)

    X_train, Y_train = X[:180], Y[:180]
    X_test, Y_test = X[180:], Y[180:]

    puente = PuenteNeuralese(dim_in=X.shape[1]).to("cuda")
    opt = torch.optim.AdamW(puente.parameters(), lr=5e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(150):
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

    dataset = generar_dataset_deducible(n_muestras=240, seed=123)
    print("Comparando razonamiento en Neuralese puro (0 tokens generados) según profundidad de bucles:\n")

    for pasos in (2, 8, 24):
        acc, ms = evaluar_profundidad(model, tokenizer, dataset, num_steps=pasos)
        print(f"  Bucles latentes: {pasos:02d} | Velocidad: {ms:5.1f} ms/problema | Precisión deducción 3 saltos: {acc:5.1f}%")

if __name__ == "__main__":
    main()
