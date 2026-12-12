import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

PROBLEMA_EN = (
    "Solve this logic puzzle. Output ONLY the final state of A, B, C, and External Link in 2 short lines:\n"
    "1) If A fails, B overloads.\n"
    "2) If B overloads OR C restarts, D enters safe mode.\n"
    "3) D is NOT in safe mode, yet total latency exceeded 500ms.\n"
    "4) Total latency exceeds 500ms ONLY if A fails, C restarts, or the External Link is saturated.\n"
    "Final state:"
)

def medir_convergencia_latente(model, input_ids, max_pasos=32):
    """Ejecuta el Prelude + bucle recurrente paso a paso midiendo cuánto cambia el vector interno."""
    with torch.no_grad():
        input_embeds = model.transformer.wte(input_ids)
        # Prelude: codifica tokens a espacio latente inicial
        x = input_embeds
        for block in model.transformer.prelude:
            x = block(x)[0] if isinstance(block(x), tuple) else block(x)

        estado_inicial = x.clone()
        h = torch.zeros_like(x)
        print("Convergencia del vector latente (último token) por vuelta:")
        for paso in range(1, max_pasos + 1):
            h_prev = h.clone()
            # Entrada al núcleo recurrente: concatenación o mezcla según arquitectura Raven
            inp = torch.cat([h, estado_inicial], dim=-1) if hasattr(model.transformer, "adapter") else (h + estado_inicial)
            if hasattr(model.transformer, "adapter"):
                inp = model.transformer.adapter(inp)
            for block in model.transformer.core_block:
                inp = block(inp)[0] if isinstance(block(inp), tuple) else block(inp)
            h = inp
            if paso > 1:
                delta = torch.norm(h[:, -1, :] - h_prev[:, -1, :]).item()
                cos = F.cosine_similarity(h[:, -1, :].float(), h_prev[:, -1, :].float(), dim=-1).item()
                if paso in (2, 4, 8, 12, 16, 24, 32):
                    print(f"  Vuelta {paso:02d} -> Delta L2: {delta:6.2f} | Similitud Coseno: {cos:.5f}")

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    mensajes = [
        {"role": "system", "content": "You are a pure logic engine. Be exact and ultra-concise."},
        {"role": "user", "content": PROBLEMA_EN},
    ]
    prompt = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    print("\n--- FASE 1: RADIOGRAFÍA DEL PENSAMIENTO LATENTE ---")
    try:
        medir_convergencia_latente(model, inputs["input_ids"], max_pasos=32)
    except Exception as e:
        print(f"(Ajustando firma interna del core_block: {e})")

    print("\n--- FASE 2: RAZONAMIENTO LATENTE + SALIDA ULTRA-COMPACTA (<=36 tokens) ---")
    for pasos in (4, 16, 32):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            salida = model.generate(
                **inputs,
                max_new_tokens=36,
                do_sample=False,
                num_steps=pasos,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000
        toks = salida.shape[1] - inputs["input_ids"].shape[1]
        resp = tokenizer.decode(salida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"\n[Bucles: {pasos:02d} | {dt_ms:5.0f} ms | {toks} tokens]\n{resp}")

if __name__ == "__main__":
    main()
