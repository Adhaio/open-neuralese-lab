import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

PROBLEMA_EN = (
    "Rules:\n"
    "- Rule 1: If A=FAIL -> B=OVERLOAD.\n"
    "- Rule 2: If B=OVERLOAD or C=RESTART -> D=SAFE_MODE.\n"
    "- Rule 3: Latency>500ms ONLY IF (A=FAIL or C=RESTART or LINK=SATURATED).\n"
    "Observed facts:\n"
    "- D is OK (NOT SAFE_MODE).\n"
    "- Latency>500ms is TRUE.\n"
    "Deduce the exact boolean state (TRUE/FALSE) of A=FAIL, B=OVERLOAD, C=RESTART, LINK=SATURATED."
)

def _extraer_tensor_latente(out) -> torch.Tensor:
    """Localiza el tensor latente o logits en la estructura de salida de RavenForCausalLM."""
    for attr in ("latent_states", "last_hidden_state", "hidden_states"):
        val = getattr(out, attr, None)
        if torch.is_tensor(val):
            return val[:, -1, :].float()
        if isinstance(val, (list, tuple)) and len(val) > 0 and torch.is_tensor(val[-1]):
            return val[-1][:, -1, :].float()
    # Fallback garantizado: distribución en espacio de salida (logits del último token)
    return out.logits[:, -1, :].float()

def ejecutar_paso_huginn(model, tokenizer, sys_prompt: str, user_prompt: str, num_steps: int, max_tokens: int = 40):
    mensajes = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        salida = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            num_steps=num_steps,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000
    toks = salida.shape[1] - inputs["input_ids"].shape[1]
    resp = tokenizer.decode(salida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return resp, dt_ms, toks

def medir_convergencia_nativa(model, tokenizer, texto: str, max_steps: int = 32):
    inputs = tokenizer(texto, return_tensors="pt").to("cuda")
    print("\n--- CONVERGENCIA INTERNA DEL ESTADO LATENTE (Huginn nativo) ---")
    prev_vec = None
    with torch.no_grad():
        for s in (1, 2, 4, 8, 12, 16, 24, 32):
            if s > max_steps:
                break
            out = model(inputs["input_ids"], num_steps=s)
            if s == 1:
                campos = list(vars(out).keys())
                print(f"  [Atributos salida Huginn]: {campos}")
            vec = _extraer_tensor_latente(out)
            if prev_vec is not None:
                cos = F.cosine_similarity(vec, prev_vec, dim=-1).item()
                l2 = torch.norm(vec - prev_vec).item()
                print(f"  Paso {s:02d} vs anterior -> Similitud Coseno: {cos:.5f} | Cambio L2: {l2:6.2f}")
            prev_vec = vec

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()

    medir_convergencia_nativa(model, tokenizer, PROBLEMA_EN, max_steps=32)

    print("\n--- MODO A: 1 CEREBRO ÚNICO (32 bucles latentes) ---")
    resp_a, ms_a, tok_a = ejecutar_paso_huginn(
        model, tokenizer,
        "You are a formal logic solver. Reply in 4 short lines: A=..., B=..., C=..., LINK=...",
        PROBLEMA_EN,
        num_steps=32, max_tokens=40,
    )
    print(f"[{ms_a:.0f} ms | {tok_a} tokens]\n{resp_a}")

    print("\n--- MODO B: ENJAMBRE DE 2 CEREBROS LATENTES (16 + 16 bucles) ---")
    hipotesis, ms_1, tok_1 = ejecutar_paso_huginn(
        model, tokenizer,
        "Output ONLY compact state assignment: A=?, B=?, C=?, LINK=?",
        PROBLEMA_EN,
        num_steps=16, max_tokens=24,
    )
    prompt_critico = (
        f"{PROBLEMA_EN}\n\n"
        f"Candidate state: {hipotesis}\n"
        "Verify backward from D=OK (NOT SAFE_MODE): if D is NOT SAFE_MODE, Rule 2 forbids B=OVERLOAD and C=RESTART. "
        "Rule 1 forbids A=FAIL. Output ONLY the corrected 4 lines: A=..., B=..., C=..., LINK=..."
    )
    veredicto, ms_2, tok_2 = ejecutar_paso_huginn(
        model, tokenizer,
        "You are a strict backward-chaining logic verifier. Output ONLY 4 short lines.",
        prompt_critico,
        num_steps=16, max_tokens=40,
    )
    print(f"Agente 1 (Hipótesis, 16 bucles, {ms_1:.0f} ms, {tok_1} toks): {hipotesis}")
    print(f"Agente 2 (Crítico,   16 bucles, {ms_2:.0f} ms, {tok_2} toks) -> Total: {ms_1 + ms_2:.0f} ms | {tok_1 + tok_2} toks\n{veredicto}")

if __name__ == "__main__":
    main()
