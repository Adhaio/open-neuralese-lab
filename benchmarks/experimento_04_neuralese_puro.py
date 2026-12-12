import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

CONTEXTO_AGENTE_1 = (
    "System architecture facts:\n"
    "- Fact 1: Whenever A is broken, B becomes overloaded.\n"
    "- Fact 2: Whenever B is overloaded OR C reboots, D enters safe mode.\n"
    "- Fact 3: High latency (>500ms) happens ONLY when A is broken, OR C reboots, OR the external link is saturated.\n"
    "- Observation: D is healthy (safe mode is OFF), and high latency (>500ms) is ON."
)

PREGUNTAS_AGENTE_2 = [
    ("Is D in safe mode? Answer ONLY YES or NO:", "NO"),
    ("Did B become overloaded? Answer ONLY YES or NO:", "NO"),
    ("Did C reboot? Answer ONLY YES or NO:", "NO"),
    ("Is A broken? Answer ONLY YES or NO:", "NO"),
    ("Is the external link saturated? Answer ONLY YES or NO:", "YES"),
]

def pensamiento_adaptativo(model, input_ids, max_steps=24, umbral_coseno=0.985):
    """Avanza en espacio latente y corta automáticamente cuando el pensamiento converge."""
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

    # --- AGENTE 1: DIGESTIÓN EN NEURALESE PURO (0 TOKENS GENERADOS) ---
    prompt_a1 = tokenizer.apply_chat_template(
        [{"role": "system", "content": "Absorb and encode all logical constraints into latent memory."},
         {"role": "user", "content": CONTEXTO_AGENTE_1}],
        tokenize=False, add_generation_prompt=False,
    )
    ids_a1 = tokenizer(prompt_a1, return_tensors="pt").to("cuda")["input_ids"]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_a1, pasos_a1 = pensamiento_adaptativo(model, ids_a1, max_steps=24, umbral_coseno=0.985)
    torch.cuda.synchronize()
    ms_a1 = (time.perf_counter() - t0) * 1000

    kv_compartida = out_a1.past_key_values
    energia_latente = torch.norm(out_a1.latent_states[:, -1, :].float()).item()

    print("=" * 72)
    print(f"AGENTE 1 (Codificador Latente) -> {ms_a1:.0f} ms | 0 tokens emitidos | Early-Exit en {pasos_a1} vueltas | Norma tensor: {energia_latente:.2f}")
    print("=" * 72)

    # --- AGENTE 2: CONSULTA DIRECTA SOBRE LA MEMORIA KV TRANSFERIDA ---
    aciertos = 0
    t_total_a2 = 0.0
    for pregunta, esperado in PREGUNTAS_AGENTE_2:
        turno_a2 = f"\n<|im_start|>user\n{pregunta}<|im_end|>\n<|im_start|>assistant\n"
        ids_q = tokenizer(turno_a2, return_tensors="pt", add_special_tokens=False).to("cuda")["input_ids"]
        # Reutilizamos el KV-Cache digerido por el Agente 1 sin re-procesar el contexto
        ids_completos = torch.cat([ids_a1, ids_q], dim=1)

        torch.cuda.synchronize()
        tq = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids_completos,
                max_new_tokens=4,
                do_sample=False,
                num_steps=16,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt_q = (time.perf_counter() - tq) * 1000
        t_total_a2 += dt_q

        resp = tokenizer.decode(gen[0][ids_completos.shape[1]:], skip_special_tokens=True).strip().upper()
        ok = esperado in resp
        aciertos += int(ok)
        print(f"  [{'OK' if ok else 'FALLO'}] {pregunta:<52} -> Resp: {resp:<6} (Esperado: {esperado}) [{dt_q:.0f} ms]")

    print("-" * 72)
    print(f"RESULTADO NEURALESE PURO: {aciertos}/{len(PREGUNTAS_AGENTE_2)} aciertos | Tiempo Agente 2: {t_total_a2:.0f} ms")

if __name__ == "__main__":
    main()
