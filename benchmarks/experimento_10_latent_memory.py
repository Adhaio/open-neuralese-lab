import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from src.neuralese_engine import MotorNeuralese

DOCUMENTOS_BASE = [
    "Report 01: Server cluster Alpha-1 in Hanoi operates on redundant power line P-09 with thermal limit 78C.",
    "Report 02: Storage array Beta-4 uses NVMe RAID-10 and experienced 0.02% packet loss during maintenance window.",
    "Report 03: Firmware v4.12 introduced a memory leak in module NetSync when MTU exceeds 9000 bytes.",
    "Report 04: Backup generator G-02 automatically engages 400ms after primary line P-09 drops below 210V.",
    "Report 05: Database shard DB-East replicates asynchronously to DB-West with a strict SLA of 120ms.",
    "Report 06: Security audit confirmed all TLS 1.3 certificates on gateway GW-07 expire on November 15.",
    "Report 07: Cooling loop C-03 valve actuator showed mechanical wear after 14,000 operational hours.",
    "Report 08: Payment microservice PayCore rejects transactions if auth-token latency exceeds 250ms.",
    "Report 09: Kernel patch 6.11-rt reduced scheduling jitter on compute nodes by 34% under peak load.",
    "Report 10: Optical transceiver SFP-28 on switch SW-04 reported RX power -14.2 dBm (warning threshold -14.0 dBm).",
    "Report 11: Edge cache node CDN-VN2 caches static assets for 3600s unless Cache-Control: no-store is present.",
    "Report 12: Batch analytics job ETL-Nightly runs at 02:00 UTC and consumes 62% of available IOPS.",
    "Report 13: Microservice Inventory-API suffered cascading timeouts when DB-East replication lag hit 480ms.",
    "Report 14: GPU worker node Rig-05 throttles clock speed by 18% whenever ambient intake exceeds 31C.",
    "Report 15: Load balancer LB-Main routes 80% traffic to Cluster-A and 20% to Cluster-B during canary tests.",
    "Report 16: Incident #884: Total outage in PayCore was triggered by NetSync memory leak under jumbo frames (MTU 9000).",
    "Report 17: UPS battery bank B-01 holds 45 minutes of full load if backup generator G-02 fails to start.",
    "Report 18: DNS resolver internal-dns-01 cached stale TTL records for 180 seconds after failover.",
    "Report 19: Audit log compliance requires immutable WORM storage retention for at least 365 days.",
    "Report 20: Switch SW-04 optical link degraded due to bent fiber patch cord near rack R-12.",
    "Report 21: Telemetry agent v2.9 reduces CPU overhead from 4.1% to 0.8% using ring-buffer batching.",
    "Report 22: API rate limiter blocks client IPs exceeding 1,200 requests per minute with HTTP 429.",
    "Report 23: Cold storage archive Glacier-Local verifies SHA-256 checksums every Sunday at 04:00 UTC.",
    "Report 24: Emergency failover drill proved DB-West promotes to primary in 3.2 seconds without data loss.",
]

PREGUNTAS_TEST = [
    ("What caused the total outage in PayCore during Incident #884?", 15),   # Report 16 (idx 15) + Report 03 (idx 2)
    ("Why did the optical transceiver on switch SW-04 degrade?", 19),          # Report 20 (idx 19) + Report 10 (idx 9)
    ("What happened when DB-East replication lag reached 480ms?", 12),        # Report 13 (idx 12) + Report 05 (idx 4)
    ("How long can UPS battery bank B-01 sustain load if G-02 fails?", 16),  # Report 17 (idx 16) + Report 04 (idx 3)
]


def main():
    motor = MotorNeuralese()

    # =========================================================================
    # FASE 1: INGESTA EN NEURALESE (Pre-digestión única a tensores latentes)
    # =========================================================================
    print("\n[FASE 1] Digiriendo 24 documentos a Memoria Latente Neuralese (16 bucles, 0 tokens emitidos)...")
    t0 = time.perf_counter()
    memoria_tensores = []
    tokens_totales_corpus = 0
    for doc in DOCUMENTOS_BASE:
        tokens_totales_corpus += len(motor.tokenizer.encode(doc))
        res = motor.pensar_latente(doc, num_steps=16)
        memoria_tensores.append(res["vector"])

    banco_latente = F.normalize(torch.stack(memoria_tensores), dim=-1)  # [24, 10560]
    dt_ingesta = time.perf_counter() - t0
    kb_memoria = (banco_latente.nelement() * 4) / 1024
    print(f"  -> 24 docs ({tokens_totales_corpus} tokens) comprimidos en {dt_ingesta:.2f}s | Tamaño en RAM: {kb_memoria:.1f} KB\n")

    # =========================================================================
    # FASE 2: CONSULTA CLÁSICA (Leer todo el corpus en tokens) vs NEURALESE
    # =========================================================================
    corpus_completo = "\n".join(DOCUMENTOS_BASE)

    print("[FASE 2] Comparativa de velocidad y consumo de tokens por consulta:\n")
    aciertos_neuralese = 0
    for pregunta, idx_esperado in PREGUNTAS_TEST:
        # A) Método Clásico: el modelo tiene que procesar todo el corpus en cada pregunta
        prompt_clasico = f"Context:\n{corpus_completo}\n\nQuestion: {pregunta}\nShort answer:"
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        _ = motor.pensar_latente(prompt_clasico, num_steps=16)
        torch.cuda.synchronize()
        ms_clasico = (time.perf_counter() - tc0) * 1000
        toks_clasico = len(motor.tokenizer.encode(prompt_clasico))

        # B) Método Neuralese: 0 tokens de documentos leídos, cruce directo en espacio vectorial
        torch.cuda.synchronize()
        tn0 = time.perf_counter()
        q_lat = motor.pensar_latente(pregunta, num_steps=16)
        q_norm = F.normalize(q_lat["vector"].unsqueeze(0), dim=-1)
        similitudes = (q_norm @ banco_latente.T).squeeze(0)
        top2_idx = torch.topk(similitudes, k=2).indices.tolist()
        torch.cuda.synchronize()
        ms_neuralese = (time.perf_counter() - tn0) * 1000
        toks_neuralese = len(motor.tokenizer.encode(pregunta))

        acierto = idx_esperado in top2_idx
        aciertos_neuralese += int(acierto)
        ahorro_tokens = (1 - toks_neuralese / toks_clasico) * 100
        speedup = ms_clasico / max(ms_neuralese, 0.1)

        print(f"Pregunta: {pregunta}")
        print(f"  - Clásico (Tokens):   {ms_clasico:6.1f} ms | {toks_clasico:4d} tokens procesados")
        print(f"  - Neuralese (Latent): {ms_neuralese:6.1f} ms | {toks_neuralese:4d} tokens (-{ahorro_tokens:.1f}% tokens) | {speedup:.1f}x más rápido | Top-2 docs: {[i+1 for i in top2_idx]} [{'OK' if acierto else 'MISS'}]\n")

    print("=" * 80)
    print(f"RESUMEN FINAL: {aciertos_neuralese}/{len(PREGUNTAS_TEST)} recuperaciones cruzadas exactas en espacio latente puro.")


if __name__ == "__main__":
    main()
