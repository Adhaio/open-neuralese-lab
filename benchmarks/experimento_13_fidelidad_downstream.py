import os
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.neuralese_engine import MotorNeuralese
from src.adapters.telemetria import AdaptadorTelemetria
from src.adapters.vision import AdaptadorVision
from src.calibrador_cartuchos import CalibradorCartuchos
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision

ACCIONES_TELEMETRIA = [
    "REPOSO_OK",
    "INFERENCIA_NORMAL",
    "ALERTA_OOM_VRAM",
    "THROTTLING_TERMICO",
    "ANOMALIA_VOLTAJE_PCIE",
    "CUELLO_BOTELLA_RED",
    "CARGA_MAXIMA_BF16",
    "RECUPERACION_TERMICA",
]

ACCIONES_VISION = [
    "TERMINAL_ACTIVA",
    "ALERTA_CRITICA_ROJA",
    "EDITOR_CODIGO",
    "DOCUMENTACION_BLANCA",
    "ADVERTENCIA_AMARILLA",
    "PANTALLA_BLOQUEADA",
    "HUD_STRATA_CIAN",
    "ERROR_RENDERIZADO",
]

@torch.no_grad()
def evaluar_modalidad(
    nombre: str,
    motor: MotorNeuralese,
    adaptador,
    codificar_fn,
    xs: torch.Tensor,
    textos: list[str],
    acciones: list[str],
    muestras_por_clase: int = 12,
    num_steps: int = 12,
):
    print(f"\n--- Evaluando Fidelidad Downstream: {nombre} ---")
    prompts_accion = [f"Estado del sistema: {txt} -> Accion recomendada: {acc}" for txt, acc in zip(textos[::muestras_por_clase], acciones)]
    banco_acciones = F.normalize(motor.pensar_lote_latente(prompts_accion, num_steps=num_steps), dim=-1)

    aciertos_cartucho = 0
    aciertos_texto = 0
    total_eval = 0
    latencias_cartucho = []
    latencias_texto = []
    tokens_texto_total = 0

    for clase_idx in range(len(acciones)):
        inicio_val = clase_idx * muestras_por_clase + int(muestras_por_clase * 0.8)
        fin_val = (clase_idx + 1) * muestras_por_clase
        for i in range(inicio_val, fin_val):
            total_eval += 1
            muestra = xs[i]
            texto_equiv = textos[i]

            # 1. Via Cartucho ONP-v1 (0 tokens de entrada sensorial)
            res_c = codificar_fn(muestra, num_steps=num_steps)
            vec_c = F.normalize(res_c["vector"].float(), dim=-1)
            pred_c = int(torch.argmax(vec_c @ banco_acciones.T).item())
            if pred_c == clase_idx:
                aciertos_cartucho += 1
            latencias_cartucho.append(res_c["latencia_ms"])

            # 2. Via Texto Clasico (codificando descripcion textual completa)
            t0 = time.perf_counter()
            toks = motor.tokenizer(texto_equiv, return_tensors="pt")["input_ids"]
            tokens_texto_total += int(toks.shape[1])
            vec_t = F.normalize(motor.pensar_lote_latente([texto_equiv], num_steps=num_steps)[0], dim=-1)
            ms_t = (time.perf_counter() - t0) * 1000.0
            pred_t = int(torch.argmax(vec_t @ banco_acciones.T).item())
            if pred_t == clase_idx:
                aciertos_texto += 1
            latencias_texto.append(ms_t)

    acc_c = (aciertos_cartucho / total_eval) * 100.0
    acc_t = (aciertos_texto / total_eval) * 100.0
    lat_c = sum(latencias_cartucho) / len(latencias_cartucho)
    lat_t = sum(latencias_texto) / len(latencias_texto)
    tok_prom = tokens_texto_total / total_eval

    print(f"Muestras evaluadas (out-of-sample): {total_eval} | Azar teorico: {100.0/len(acciones):.1f}%")
    print(f"  [Cartucho ONP-v1 · 0 tokens] Exact Match: {acc_c:5.1f}% ({aciertos_cartucho}/{total_eval}) | Latencia: {lat_c:5.2f} ms")
    print(f"  [Texto Clasico · ~{tok_prom:.0f} tokens] Exact Match: {acc_t:5.1f}% ({aciertos_texto}/{total_eval}) | Latencia: {lat_t:5.2f} ms")
    print(f"  -> Retencion de fidelidad frente a texto: {(acc_c / max(acc_t, 1e-5)) * 100.0:.1f}% | Ahorro tokens: 100%")

@torch.no_grad()
def _codificar_tensor_vision(adap_vis: AdaptadorVision, img_t: torch.Tensor, num_steps: int = 12) -> dict:
    x = img_t.unsqueeze(0).to(adap_vis.device)
    if adap_vis.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    emb = adap_vis.proyector(x).to(dtype=next(adap_vis.motor.model.parameters()).dtype)
    if emb.dim() == 2:
        emb = emb.unsqueeze(1)
    seq_len = emb.size(1)
    dummy_ids = torch.zeros((1, seq_len), dtype=torch.long, device=adap_vis.device)
    out = adap_vis.motor.model(input_ids=dummy_ids, input_embeds=emb, num_steps=num_steps)
    h = out.latent_states.float()
    vec = F.normalize(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1).squeeze(0), dim=-1)

    if adap_vis.device == "cuda":
        torch.cuda.synchronize()
    return {
        "vector": vec,
        "latencia_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "bucles": num_steps,
        "tokens_generados": 0,
        "latents_inyectados": seq_len,
        "modalidad": "vision",
    }

def main():
    torch.manual_seed(42)
    print("=== EXPERIMENTO 13: Benchmark de Fidelidad Downstream (Cartucho 0-Tokens vs Texto) ===")
    motor = MotorNeuralese()

    # 1. Evaluar Telemetria con cartucho calibrado (num_latents=4)
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=12)
    adap_tel = AdaptadorTelemetria(motor, num_latents=4)
    cal_tel = CalibradorCartuchos(motor, adap_tel.proyector)
    cal_tel.cargar_cartucho(ROOT / "artifacts" / "cartucho_telemetria_v1.pt")
    evaluar_modalidad(
        "Telemetria Fisica -> Diagnostico",
        motor,
        adap_tel,
        adap_tel.codificar_senal,
        x_tel,
        txt_tel,
        ACCIONES_TELEMETRIA,
    )

    # 2. Evaluar Vision con cartucho calibrado (num_latents=4)
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=12)
    adap_vis = AdaptadorVision(motor, num_latents=4)
    cal_vis = CalibradorCartuchos(motor, adap_vis.proyector)
    cal_vis.cargar_cartucho(ROOT / "artifacts" / "cartucho_vision_v1.pt")
    evaluar_modalidad(
        "Vision Interfaz -> Estado",
        motor,
        adap_vis,
        lambda img_t, num_steps=12: _codificar_tensor_vision(adap_vis, img_t, num_steps),
        x_vis,
        txt_vis,
        ACCIONES_VISION,
    )

if __name__ == "__main__":
    main()
