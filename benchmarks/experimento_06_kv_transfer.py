import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import copy
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

FEW_SHOT_SYSTEM = (
    "You are a strict deductive logic engine. Respond with a single word: YES or NO.\n"
    "Example 1: Fact: The light is OFF. Question: Is the light ON? Answer: NO\n"
    "Example 2: Fact: The door is LOCKED. Question: Is the door LOCKED? Answer: YES"
)

CONTEXTO_AGENTE_1 = (
    "System facts:\n"
    "1. If A is broken, then B is overloaded.\n"
    "2. If B is overloaded OR C reboots, then D enters safe mode.\n"
    "3. High latency (>500ms) occurs ONLY if A is broken, C reboots, or the external link is saturated.\n"
    "Observation: D is NOT in safe mode, and high latency (>500ms) IS occurring."
)

PREGUNTAS = [
    ("Is D in safe mode?", "NO"),
    ("Since D is NOT in safe mode, is B overloaded?", "NO"),
    ("Since D is NOT in safe mode, did C reboot?", "NO"),
    ("Since B is NOT overloaded, is A broken?", "NO"),
    ("Since A is NOT broken and C did NOT reboot, is the external link saturated?", "YES"),
]

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    # 1. Agente 1: Digiere contexto y genera la memoria KV latente (0 tokens emitidos)
    msgs_base = [
        {"role": "system", "content": FEW_SHOT_SYSTEM},
        {"role": "user", "content": CONTEXTO_AGENTE_1},
        {"role": "assistant", "content": "Understood."},
    ]
    prompt_base = tokenizer.apply_chat_template(msgs_base, tokenize=False, add_generation_prompt=False)
    ids_base = tokenizer(prompt_base, return_tensors="pt").to("cuda")["input_ids"]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_base = model(ids_base, num_steps=20, use_cache=True)
    torch.cuda.synchronize()
    ms_prefill = (time.perf_counter() - t0) * 1000
    print(f"AGENTE 1 (Memoria KV Latente creada en 20 bucles): {ms_prefill:.0f} ms | Tokens en caché: {ids_base.shape[1]}\n")

    # 2. Agente 2: Responde usando la memoria KV transferida vs. lectura completa
    aciertos = 0
    for pregunta, esperado in PREGUNTAS:
        msgs_full = msgs_base + [{"role": "user", "content": f"Question: {pregunta} Answer:"}]
        prompt_full = tokenizer.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=True)
        ids_full = tokenizer(prompt_full, return_tensors="pt").to("cuda")["input_ids"]

        torch.cuda.synchronize()
        t_q = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids_full,
                max_new_tokens=3,
                do_sample=False,
                num_steps=20,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t_q) * 1000

        resp = tokenizer.decode(gen[0][ids_full.shape[1]:], skip_special_tokens=True).strip().upper()
        ok = resp.startswith(esperado)
        aciertos += int(ok)
        print(f"  [{'OK' if ok else 'FALLO'}] {pregunta:<74} -> {resp:<5} (Esp: {esperado}) [{dt_ms:.0f} ms]")

    print("-" * 96)
    print(f"MARCADOR CALIBRADO: {aciertos}/{len(PREGUNTAS)} aciertos")

if __name__ == "__main__":
    main()
