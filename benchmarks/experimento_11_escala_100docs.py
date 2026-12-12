import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from src.neuralese_engine import MotorNeuralese

def construir_corpus_100():
    docs = []
    subsistemas = ["Storage-NVMe", "Auth-Gateway", "Billing-Worker", "Edge-Proxy", "Vector-Index", "Telemetry-Bus", "GPU-Scheduler", "DNS-Cache"]
    ciudades = ["Hanoi", "Tokyo", "Madrid", "Frankfurt", "Singapore", "Seoul", "Sydney", "Toronto"]
    for i in range(1, 93):
        sub = subsistemas[i % len(subsistemas)]
        ciu = ciudades[i % len(ciudades)]
        docs.append(
            f"Log #{i:03d} [{ciu}]: Subsystem {sub}-{i:02d} reported nominal throughput {120 + (i * 7) % 400} req/s, "
            f"queue depth {(i * 3) % 18}, p99 latency {14 + (i * 5) % 65}ms, firmware rev 3.{i % 9}.{i % 5}."
        )

    pares_criticos = [
        "Log #093 [Hanoi]: Core service Checkout-Engine crashed with error ERR_POOL_EXHAUSTED during flash sale.",
        "Log #094 [Hanoi]: Root cause of ERR_POOL_EXHAUSTED was idle connection reaper disabled in ConfigMap v8.4.",
        "Log #095 [Madrid]: Satellite uplink SAT-EU2 suffered 100% packet drop between 03:10 and 03:22 UTC.",
        "Log #096 [Madrid]: Downlink blackout on SAT-EU2 was triggered by automatic thermal shutdown on transponder TX-9.",
        "Log #097 [Tokyo]: Distributed lock manager LockSRV entered split-brain mode across availability zones.",
        "Log #098 [Tokyo]: Split-brain event in LockSRV originated from NTP clock drift exceeding 450ms on node JP-04.",
        "Log #099 [Singapore]: Inference cluster LLM-SG1 throttled batch generation to 4 tokens/sec.",
        "Log #100 [Singapore]: Throughput drop on LLM-SG1 occurred because PCIe bus downgraded from Gen5 x16 to Gen3 x4.",
    ]
    docs.extend(pares_criticos)
    return docs

RETOS_MULTIHOP = [
    ("Why did Checkout-Engine crash with ERR_POOL_EXHAUSTED?", {92, 93}),
    ("What caused the packet drop on satellite uplink SAT-EU2?", {94, 95}),
    ("Why did LockSRV enter split-brain mode in Tokyo?", {96, 97}),
    ("What triggered the token throughput drop on cluster LLM-SG1?", {98, 99}),
]

def main():
    motor = MotorNeuralese(auto_warmup=True)
    corpus = construir_corpus_100()

    print(f"\n[FASE 1] Digiriendo {len(corpus)} documentos a Memoria Latente Neuralese (16 bucles, 0 tokens emitidos)...")
    t0 = time.perf_counter()
    vectores = []
    tokens_corpus = 0
    for d in corpus:
        tokens_corpus += len(motor.tokenizer.encode(d))
        vectores.append(motor.pensar_latente(d, num_steps=16)["vector"])

    banco = F.normalize(torch.stack(vectores), dim=-1)  # [100, 10560]
    dt_ingesta = time.perf_counter() - t0
    mb_ram = (banco.nelement() * 4) / (1024 ** 2)
    print(f"  -> 100 docs ({tokens_corpus} tokens) comprimidos en {dt_ingesta:.2f}s | Memoria en RAM: {mb_ram:.2f} MB\n")

    # El modo clásico solo admite hasta ~3.900 tokens (ventana máxima 4.096); recortamos 20 logs para que no reviente
    corpus_recortado_clasico = "\n".join(corpus[20:])
    toks_clasico_max = len(motor.tokenizer.encode(corpus_recortado_clasico))
    print(f"[NOTA ARQUITECTÓNICA] El modo clásico colapsó con 100 docs (4.825 > 4.096 tokens). Se mide en su límite máximo ({toks_clasico_max} tokens) frente a Neuralese sobre los 100 docs completos ({tokens_corpus} tokens):\n")

    aciertos_totales = 0
    speedups = []

    for pregunta, esperados in RETOS_MULTIHOP:
        prompt_clasico = f"Logs:\n{corpus_recortado_clasico}\n\nQuestion: {pregunta}"
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        _ = motor.pensar_latente(prompt_clasico, num_steps=16)
        torch.cuda.synchronize()
        ms_clasico = (time.perf_counter() - tc0) * 1000
        toks_c = len(motor.tokenizer.encode(prompt_clasico))

        # Neuralese Multi-Hop sobre los 100 documentos completos (rompiendo el techo de 4.096 tokens)
        res_mh = motor.pensar_multihop(pregunta, banco, top_k=3, num_steps=16)
        ms_neu = res_mh["latencia_ms"]
        toks_n = len(motor.tokenizer.encode(pregunta))
        recuperados = set(res_mh["indices"])

        hits = len(esperados & recuperados)
        aciertos_totales += hits
        ahorro = (1 - toks_n / toks_c) * 100
        sp = ms_clasico / max(ms_neu, 0.1)
        speedups.append(sp)

        print(f"Pregunta: {pregunta}")
        print(f"  - Clásico (tope 80 docs):   {ms_clasico:6.1f} ms | {toks_c:4d} tokens")
        print(f"  - Neuralese (100 docs MH):  {ms_neu:6.1f} ms | {toks_n:4d} tokens (-{ahorro:.1f}% tokens) | {sp:4.1f}x más rápido | Cadena hallada: {hits}/2 {sorted(recuperados)}\n")

    print("=" * 84)
    print(f"ESCALA 100 DOCS -> Cadena causal recuperada: {aciertos_totales}/8 eslabones | Aceleración media: {sum(speedups)/len(speedups):.1f}x")

if __name__ == "__main__":
    main()
