import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SustratoVivoONPv3, resumir_diagnostico_legible
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA

ENDPOINT_LLM = "http://127.0.0.1:8080/v1/chat/completions"


def serializar_telemetria_cruda_verbose(vec: torch.Tensor, paso: int) -> str:
    """Genera un payload JSON realista tipo HWiNFO64 / NVML con ventana de 10 muestras (2.5s)."""
    vals = [round(float(v), 4) for v in vec.tolist()]
    ventana = []
    for k in range(10):
        jitter = [round(vals[i] + (0.002 * ((k - 5) if i % 2 == 0 else (5 - k))), 4) for i in range(len(vals))]
        ventana.append({
            "sample_offset_ms": -250 * (9 - k),
            "channels": {f"sensor_hwinfo_{i:02d}": jitter[i] for i in range(len(vals))},
        })
    registro = {
        "timestamp_utc": f"2026-12-14T02:10:{paso % 60:02d}Z",
        "host": "WORKSTATION-RTX5070TI-BLACKWELL",
        "subsystems": ["NVML_GPU0", "ACPI_THERMAL", "DDR5_IMC", "PCIE_GEN5_X16", "VRM_PHASE_MONITOR"],
        "sampling_interval_ms": 250,
        "window_samples_2_5s": ventana,
    }
    return json.dumps(registro, indent=2)


def consultar_llm_local(system_prompt: str, user_prompt: str, max_tokens: int = 1024) -> dict:
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_budget_tokens": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        ENDPOINT_LLM,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    texto = (msg.get("content") or "").strip()
    if "</think>" in texto:
        texto = texto.split("</think>")[-1].strip()
    usage = data.get("usage", {})
    return {
        "texto": texto,
        "prompt_tokens": int(usage.get("prompt_tokens", max(1, len(system_prompt + user_prompt) // 4))),
        "completion_tokens": int(usage.get("completion_tokens", max(1, len(texto) // 4))),
        "latencia_ms": round(dt_ms, 2),
    }

def ejecutar_ab(num_muestras: int = 32) -> None:
    torch.manual_seed(42)
    sustrato = SustratoVivoONPv3.cargar(SUSTRATO_TEL_DEFAULT)
    xs, _ = construir_dataset_telemetria(16)
    num_clases = len(ACCIONES_TELEMETRIA)

    # Extraemos las 32 muestras out-of-sample (indices 12..15 de cada clase)
    x_eval, y_eval = [], []
    for c in range(num_clases):
        for j in range(c * 16 + 12, c * 16 + 16):
            x_eval.append(xs[j].reshape(-1))
            y_eval.append(c)
    x_eval = x_eval[:num_muestras]
    y_eval = y_eval[:num_muestras]

    catalogo_str = ", ".join(ACCIONES_TELEMETRIA)
    sys_full = (
        "Eres un controlador de telemetria de hardware. Analiza el JSON crudo de sensores "
        f"y responde UNICAMENTE con una de estas etiquetas exactas: [{catalogo_str}]."
    )
    sys_onp = (
        "Eres un ejecutor de directivas verificadas ONP-v3.0. "
        "Extrae y confirma unicamente el codigo de accion indicado en el paquete latente."
    )

    tokens_a, lat_a, ok_a = [], [], 0
    tokens_b, lat_b, ok_b = [], [], 0

    for idx, (vec, y_true) in enumerate(zip(x_eval, y_eval)):
        esperada = ACCIONES_TELEMETRIA[y_true]

        # MODO A: Contexto completo en texto crudo
        json_crudo = serializar_telemetria_cruda_verbose(vec, idx)
        res_a = consultar_llm_local(sys_full, f"Telemetria actual:\n{json_crudo}\nAccion:")
        tokens_a.append(res_a["prompt_tokens"])
        lat_a.append(res_a["latencia_ms"])
        if esperada in res_a["texto"]:
            ok_a += 1

        # MODO B: Sustrato ONP-v3 (0 MB VRAM) + paquete compacto
        diag = sustrato.inferir_continuo(vec.tolist(), actualizar_memoria=False)
        paquete = resumir_diagnostico_legible(diag)
        res_b = consultar_llm_local(sys_onp, paquete)
        tokens_b.append(res_b["prompt_tokens"])
        lat_b.append(res_b["latencia_ms"])
        if esperada in res_b["texto"]:
            ok_b += 1

    mean_tok_a = float(np.mean(tokens_a))
    mean_tok_b = float(np.mean(tokens_b))
    ahorro_pct = (1.0 - (mean_tok_b / max(1.0, mean_tok_a))) * 100.0

    print(f"\n=== BENCHMARK A/B: CONTEXTO COMPLETO vs SUSTRATO ONP-v3 (N={len(x_eval)}) ===")
    print(f"  [Modo A - Texto Crudo HWiNFO64] Prompt Tokens={mean_tok_a:.1f} | Latencia P50={np.percentile(lat_a, 50):.1f}ms | EM={ok_a*100/len(x_eval):.1f}% ({ok_a}/{len(x_eval)})")
    print(f"  [Modo B - Sustrato ONP-v3 CPU]  Prompt Tokens={mean_tok_b:.1f} | Latencia P50={np.percentile(lat_b, 50):.1f}ms | EM={ok_b*100/len(x_eval):.1f}% ({ok_b}/{len(x_eval)})")
    print(f"  --> Ahorro Real Medido de Tokens de Entrada: {ahorro_pct:.2f}% ({mean_tok_a:.0f} -> {mean_tok_b:.0f} tokens)")


if __name__ == "__main__":
    try:
        ejecutar_ab(32)
    except urllib.error.URLError as exc:
        print(f"[AVISO] No se pudo conectar a {ENDPOINT_LLM} ({exc}). Arranca PolyStrata-v2 antes de correr el A/B.")
