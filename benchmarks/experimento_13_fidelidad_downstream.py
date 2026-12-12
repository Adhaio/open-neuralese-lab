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
from src.layer_probe import LayerProbe, InyectorLatenteONP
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
    presion_onp_v2: float = 0.25,
):
    print(f"\n--- Evaluando Fidelidad Downstream: {nombre} ---")
    prompts_accion = [
        f"Estado del sistema: {txt} -> Accion recomendada: {acc}"
        for txt, acc in zip(textos[::muestras_por_clase], acciones)
    ]
    banco_acciones = F.normalize(motor.pensar_lote_latente(prompts_accion, num_steps=num_steps), dim=-1)

    # Sondeo agnostico ONP-v2 (LayerProbe) sobre el modelo cargado
    prompt_base_v2 = "Estado operativo del sistema:"
    entrada_sonda = motor.tokenizer(prompt_base_v2, return_tensors="pt").to(next(motor.model.parameters()).device)
    perfil_v2 = LayerProbe.sondar_modelo(
        motor.model,
        {"input_ids": entrada_sonda["input_ids"]},
        inicio_ratio=0.12,
        corte_ratio=0.70,
        presion_relativa=presion_onp_v2,
    )
    print(
        f"  [LayerProbe ONP-v2] Arquitectura: {perfil_v2.arquitectura} | "
        f"Ventana: L{perfil_v2.capa_inicio}->L{perfil_v2.capa_corte}/{perfil_v2.total_capas} | "
        f"Escala RMS rec: {perfil_v2.escala_inyeccion_recomendada}"
    )

    aciertos_v1 = 0
    aciertos_v2 = 0
    aciertos_texto = 0
    cos_v1_total = 0.0
    cos_v2_total = 0.0
    total_eval = 0

    latencias_v1 = []
    latencias_v2 = []
    latencias_texto = []
    tokens_texto_total = 0

    for clase_idx in range(len(acciones)):
        inicio_val = clase_idx * muestras_por_clase + int(muestras_por_clase * 0.8)
        fin_val = (clase_idx + 1) * muestras_por_clase
        for i in range(inicio_val, fin_val):
            total_eval += 1
            muestra = xs[i]
            texto_equiv = textos[i]

            # 1. Via Cartucho ONP-v1 (Capa 0 · 0 tokens de entrada sensorial)
            res_c = codificar_fn(muestra, num_steps=num_steps)
            vec_v1 = F.normalize(res_c["vector"].float(), dim=-1)
            scores_v1 = vec_v1 @ banco_acciones.T
            if int(torch.argmax(scores_v1).item()) == clase_idx:
                aciertos_v1 += 1
            cos_v1_total += float(scores_v1[clase_idx].item())
            latencias_v1.append(res_c["latencia_ms"])

            # 2. Via Cartucho ONP-v2 (Inyeccion Profunda Adaptativa via Forward Hooks · 0 tokens sensoriales)
            t_v2 = time.perf_counter()
            vec_residual = vec_v1[: perfil_v2.hidden_size]
            with InyectorLatenteONP(
                motor.model,
                perfil_v2,
                vec_residual,
                presion_relativa=presion_onp_v2,
                decaimiento_ventana=0.15,
            ):
                vec_v2 = F.normalize(
                    motor.pensar_lote_latente([prompt_base_v2], num_steps=num_steps)[0].float(),
                    dim=-1,
                )
            ms_v2 = (time.perf_counter() - t_v2) * 1000.0
            scores_v2 = vec_v2 @ banco_acciones.T
            if int(torch.argmax(scores_v2).item()) == clase_idx:
                aciertos_v2 += 1
            cos_v2_total += float(scores_v2[clase_idx].item())
            latencias_v2.append(ms_v2)

            # 3. Via Texto Clasico (codificando descripcion textual completa)
            t0 = time.perf_counter()
            toks = motor.tokenizer(texto_equiv, return_tensors="pt")["input_ids"]
            tokens_texto_total += int(toks.shape[1])
            vec_t = F.normalize(motor.pensar_lote_latente([texto_equiv], num_steps=num_steps)[0].float(), dim=-1)
            ms_t = (time.perf_counter() - t0) * 1000.0
            if int(torch.argmax(vec_t @ banco_acciones.T).item()) == clase_idx:
                aciertos_texto += 1
            latencias_texto.append(ms_t)

    acc_v1 = (aciertos_v1 / total_eval) * 100.0
    acc_v2 = (aciertos_v2 / total_eval) * 100.0
    acc_t = (aciertos_texto / total_eval) * 100.0
    lat_v1 = sum(latencias_v1) / len(latencias_v1)
    lat_v2 = sum(latencias_v2) / len(latencias_v2)
    lat_t = sum(latencias_texto) / len(latencias_texto)
    tok_prom = tokens_texto_total / total_eval

    print(f"Muestras evaluadas (out-of-sample): {total_eval} | Azar teorico: {100.0/len(acciones):.1f}%")
    print(
        f"  [Cartucho ONP-v1 · Capa 0]     Exact Match: {acc_v1:5.1f}% ({aciertos_v1}/{total_eval}) | "
        f"Coseno oro: {cos_v1_total/total_eval:.4f} | Latencia: {lat_v1:5.2f} ms"
    )
    print(
        f"  [Cartucho ONP-v2 · LayerProbe] Exact Match: {acc_v2:5.1f}% ({aciertos_v2}/{total_eval}) | "
        f"Coseno oro: {cos_v2_total/total_eval:.4f} | Latencia: {lat_v2:5.2f} ms"
    )
    print(
        f"  [Texto Clasico · ~{tok_prom:.0f} tokens]  Exact Match: {acc_t:5.1f}% ({aciertos_texto}/{total_eval}) | "
        f"Latencia: {lat_t:5.2f} ms"
    )
    print(
        f"  -> Delta ONP-v2 vs ONP-v1: {acc_v2 - acc_v1:+5.1f} pts | "
        f"Retencion ONP-v2 vs Texto: {(acc_v2 / max(acc_t, 1e-5)) * 100.0:.1f}% | Ahorro tokens: 100%"
    )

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

def _leer_num_latents_cartucho(ruta_pt: Path, default: int = 1) -> int:
    data = torch.load(ruta_pt, map_location="cpu", weights_only=True)
    return int(data.get("num_latents") or data.get("manifest", {}).get("num_latents", default))

def main():
    torch.manual_seed(42)
    print("=== EXPERIMENTO 13: Benchmark de Fidelidad Downstream (ONP-v1 vs ONP-v2 LayerProbe vs Texto) ===")
    motor = MotorNeuralese()

    # 1. Evaluar Telemetria con cartucho calibrado (autodetectando num_latents del .pt)
    ruta_tel = ROOT / "artifacts" / "cartucho_telemetria_v1.pt"
    n_lat_tel = _leer_num_latents_cartucho(ruta_tel, default=1)
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=12)
    adap_tel = AdaptadorTelemetria(motor, num_latents=n_lat_tel)
    cal_tel = CalibradorCartuchos(motor, adap_tel.proyector)
    cal_tel.cargar_cartucho(ruta_tel)
    evaluar_modalidad(
        "Telemetria Fisica -> Diagnostico",
        motor,
        adap_tel,
        adap_tel.codificar_senal,
        x_tel,
        txt_tel,
        ACCIONES_TELEMETRIA,
    )

    # 2. Evaluar Vision con cartucho calibrado (autodetectando num_latents del .pt)
    ruta_vis = ROOT / "artifacts" / "cartucho_vision_v1.pt"
    n_lat_vis = _leer_num_latents_cartucho(ruta_vis, default=1)
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=12)
    adap_vis = AdaptadorVision(motor, num_latents=n_lat_vis)
    cal_vis = CalibradorCartuchos(motor, adap_vis.proyector)
    cal_vis.cargar_cartucho(ruta_vis)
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
