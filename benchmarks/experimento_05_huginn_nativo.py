import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

CONTEXTO_AGENTE_1 = (
    "System facts:\n"
    "1. If A is broken, then B is overloaded.\n"
    "2. If B is overloaded OR C reboots, then D enters safe mode.\n"
    "3. High latency (>500ms) occurs ONLY if A is broken, C reboots, or the external link is saturated.\n"
    "Current observation: D is NOT in safe mode, and high latency (>500ms) IS occurring."
)

PREGUNTAS_AGENTE_2 = [
    ("Based on the observation, is D in safe mode? Reply strictly with YES or NO.", "NO"),
    ("Since D is NOT in safe mode, is B overloaded? Reply strictly with YES or NO.", "NO"),
    ("Since D is NOT in safe mode, did C reboot? Reply strictly with YES or NO.", "NO"),
    ("Since B is NOT overloaded, is A broken? Reply strictly with YES or NO.", "NO"),
    ("Since A is NOT broken and C did NOT reboot, yet high latency is occurring, is the external link saturated? Reply strictly with YES or NO.", "YES"),
]

def pensamiento_adaptativo(model, input_ids, max_steps=24, umbral_coseno=0.985):
    prev = None
    pasos_usados = 0
    out = None
    for s in (4, 8, 12, 16, 20, 24):
        if s > max_steps:
            break
        out = model(input_ids, num_steps=s)
        pasos_usados = s
        vec = out.latent_states[:, -1, :].float()
        if prev is not None:
            cos = F.cosine_similarity(vec, prev, dim=-1).item()
            if cos >= umbral_coseno:
                break
        prev = vec
    return out, pasos_usados

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    # 1. Agente 1: Digiere los hechos con plantilla nativa y Early-Exit latente (0 tokens emitidos)
    msgs_base = [
        {"role": "system", "content": "You are an exact deductive logic engine. Answer only YES or NO."},
        {"role": "user", "content": CONTEXTO_AGENTE_1},
        {"role": "assistant", "content": "Facts encoded."},
    ]
    prompt_a1 = tokenizer.apply_chat_template(msgs_base, tokenize=False, add_generation_prompt=False)
    ids_a1 = tokenizer(prompt_a1, return_tensors="pt").to("cuda")["input_ids"]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_a1, pasos_a1 = pensamiento_adaptativo(model, ids_a1, max_steps=24, umbral_coseno=0.985)
    torch.cuda.synchronize()
    ms_a1 = (time.perf_counter() - t0) * 1000

    print("=" * 72)
    print(f"AGENTE 1 (Codificador Latente) -> {ms_a1:.0f} ms | 0 tokens emitidos | Early-Exit en {pasos_a1} vueltas")
    print("=" * 72)

    # 2. Agente 2: Razonamiento encadenado sobre la plantilla nativa de Huginn
    aciertos = 0
    t_total_a2 = 0.0
    for pregunta, esperado in PREGUNTAS_AGENTE_2:
        msgs_q = msgs_base + [{"role": "user", "content": pregunta}]
        prompt_q = tokenizer.apply_chat_template(msgs_q, tokenize=False, add_generation_prompt=True)
        ids_q = tokenizer(prompt_q, return_tensors="pt").to("cuda")["input_ids"]

        torch.cuda.synchronize()
        tq = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids_q,
                max_new_tokens=6,
                do_sample=False,
                num_steps=16,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt_q = (time.perf_counter() - tq) * 1000
        t_total_a2 += dt_q

        resp = tokenizer.decode(gen[0][ids_q.shape[1]:], skip_special_tokens=True).strip().upper()
        ok = esperado in resp.split() or resp.startswith(esperado)
        aciertos += int(ok)
        print(f"  [{'OK' if ok else 'FALLO'}] Esperado: {esperado:<3} | Resp: {resp:<10} [{dt_q:.0f} ms]")

    print("-" * 72)
    print(f"RESULTADO NEURALESE NATIVO: {aciertos}/{len(PREGUNTAS_AGENTE_2)} aciertos | Tiempo total Agente 2: {t_total_a2:.0f} ms")

if __name__ == "__main__":
    main()
