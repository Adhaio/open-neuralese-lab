import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"

PROBLEMA_LOGICO = (
    "Analiza con rigor y responde solo con la conclusión final y una breve justificación:\n"
    "En un servidor hay 4 nodos (A, B, C, D). "
    "1) Si A falla, B se sobrecarga. "
    "2) Si B se sobrecarga o C se reinicia, D entra en modo seguro. "
    "3) D NO está en modo seguro, pero la latencia total superó los 500 ms. "
    "4) La latencia total solo supera los 500 ms si A falla o C se reinicia, o si el enlace externo está saturado. "
    "¿Qué ocurrió con A, B, C y el enlace externo?"
)

def main():
    assert torch.cuda.is_available(), "CUDA no disponible"
    print(f"GPU activa: {torch.cuda.get_device_name(0)}")
    print(f"Cargando {MODEL_ID} en bfloat16 (caché en ~/.cache/huggingface)...")

    t_carga = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Modelo cargado en {time.perf_counter() - t_carga:.1f}s | VRAM base: {torch.cuda.memory_allocated() / 1024**3:.2f} GB\n")

    mensajes = [
        {"role": "system", "content": "Eres un motor de razonamiento lógico preciso y conciso."},
        {"role": "user", "content": PROBLEMA_LOGICO},
    ]
    prompt = tokenizer.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    for pasos_latentes in (2, 8, 16, 32):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            salida = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                num_steps=pasos_latentes,
                pad_token_id=tokenizer.eos_token_id,
            )

        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000
        nuevos_tokens = salida.shape[1] - inputs["input_ids"].shape[1]
        vram_pico = torch.cuda.max_memory_allocated() / 1024**3
        texto_resp = tokenizer.decode(salida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        print("=" * 72)
        print(f"BUCLES LATENTES (num_steps): {pasos_latentes} | Tiempo: {dt_ms:.0f} ms | Tokens salida: {nuevos_tokens} | VRAM pico: {vram_pico:.2f} GB")
        print("-" * 72)
        print(texto_resp)
        print()

if __name__ == "__main__":
    main()
