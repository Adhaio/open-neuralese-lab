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
    presion_onp_v2: float = 0.45,
    proyector_deep=None,
    max_pasadas_v2: int | None = 4,
):
    print(f"\n--- Evaluando Fidelidad Downstream: {nombre} ---")
    prompts_accion = [
        f"Estado del sistema: {txt} -> Accion recomendada: {acc}"
        for txt, acc in zip(textos[::muestras_por_clase], acciones)
    ]
    banco_acciones = F.normalize(motor.pensar_lote_latente(prompts_accion, num_steps=num_steps), dim=-1)
    banco_acciones = F.normalize(banco_acciones - banco_acciones.mean(dim=0, keepdim=True), dim=-1)


    prompt_base_v2 = "Estado operativo del sistema:"
    device_motor = next(motor.model.parameters()).device
    entrada_sonda = motor.tokenizer(prompt_base_v2, return_tensors="pt").to(device_motor)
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
        f"Escala RMS rec: {perfil_v2.escala_inyeccion_recomendada} | max_pasadas={max_pasadas_v2}"
    )

    aciertos_v1, aciertos_v2, aciertos_texto = 0, 0, 0
    cos_v1_total, cos_v2_total, total_eval, tokens_texto_total = 0.0, 0.0, 0, 0
    latencias_v1, latencias_v2, latencias_texto = [], [], []

    for clase_idx in range(len(acciones)):
        inicio_val = clase_idx * muestras_por_clase + int(muestras_por_clase * 0.8)
        fin_val = (clase_idx + 1) * muestras_por_clase
        for i in range(inicio_val, fin_val):
            total_eval += 1
            muestra, texto_equiv = xs[i], textos[i]

            res_c = codificar_fn(muestra, num_steps=num_steps)
            vec_v1 = F.normalize(res_c["vector"].float(), dim=-1)
            scores_v1 = vec_v1 @ banco_acciones.T
            if int(torch.argmax(scores_v1).item()) == clase_idx:
                aciertos_v1 += 1
            cos_v1_total += float(scores_v1[clase_idx].item())
            latencias_v1.append(res_c["latencia_ms"])

            t_v2 = time.perf_counter()
            if proyector_deep is not None:
                vec_residual = proyector_deep(muestra.unsqueeze(0).to(device_motor).float()).squeeze(0)
            else:
                vec_residual = vec_v1[: perfil_v2.hidden_size]

            with InyectorLatenteONP(
                motor.model,
                perfil_v2,
                vec_residual,
                presion_relativa=presion_onp_v2,
                decaimiento_ventana=0.15,
                max_pasadas_por_capa=max_pasadas_v2,
            ):
                vec_v2 = F.normalize(
                    motor.pensar_lote_latente([prompt_base_v2], num_steps=num_steps)[0].float(),
                    dim=-1,
                )
            latencias_v2.append((time.perf_counter() - t_v2) * 1000.0)
            scores_v2 = vec_v2 @ banco_acciones.T
            if int(torch.argmax(scores_v2).item()) == clase_idx:
                aciertos_v2 += 1
            cos_v2_total += float(scores_v2[clase_idx].item())

            t0 = time.perf_counter()
            toks = motor.tokenizer(texto_equiv, return_tensors="pt")["input_ids"]
            tokens_texto_total += int(toks.shape[1])
            vec_t = F.normalize(motor.pensar_lote_latente([texto_equiv], num_steps=num_steps)[0].float(), dim=-1)
            latencias_texto.append((time.perf_counter() - t0) * 1000.0)
            if int(torch.argmax(vec_t @ banco_acciones.T).item()) == clase_idx:
                aciertos_texto += 1

    acc_v1, acc_v2, acc_t = (aciertos_v1 / total_eval) * 100.0, (aciertos_v2 / total_eval) * 100.0, (aciertos_texto / total_eval) * 100.0
    print(f"Muestras evaluadas (out-of-sample): {total_eval} | Azar teorico: {100.0/len(acciones):.1f}%")
    print(f"  [Cartucho ONP-v1 · Capa 0]     Exact Match: {acc_v1:5.1f}% ({aciertos_v1}/{total_eval}) | Coseno oro: {cos_v1_total/total_eval:.4f} | Latencia: {sum(latencias_v1)/total_eval:5.2f} ms")
    print(f"  [Cartucho ONP-v2 · LayerProbe] Exact Match: {acc_v2:5.1f}% ({aciertos_v2}/{total_eval}) | Coseno oro: {cos_v2_total/total_eval:.4f} | Latencia: {sum(latencias_v2)/total_eval:5.2f} ms")
    print(f"  [Texto Clasico · ~{tokens_texto_total/total_eval:.0f} tokens]  Exact Match: {acc_t:5.1f}% ({aciertos_texto}/{total_eval}) | Latencia: {sum(latencias_texto)/total_eval:5.2f} ms")
    print(f"  -> Delta ONP-v2 vs ONP-v1: {acc_v2 - acc_v1:+5.1f} pts | Retencion ONP-v2 vs Texto: {(acc_v2 / max(acc_t, 1e-5)) * 100.0:.1f}% | Ahorro tokens: 100%")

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

def _filtrar_split_train(xs: torch.Tensor, textos: list[str], num_clases: int, muestras_por_clase: int = 12):
    idx_tr = []
    n_tr = int(muestras_por_clase * 0.8)
    for c in range(num_clases):
        ini = c * muestras_por_clase
        idx_tr.extend(range(ini, ini + n_tr))
    return xs[idx_tr], [textos[i] for i in idx_tr]

def main():
    torch.manual_seed(42)
    print("=== EXPERIMENTO 13: Benchmark de Fidelidad Downstream (ONP-v1 vs ONP-v2 Deep-Target vs Texto) ===")
    motor = MotorNeuralese()
    entrada_sonda = motor.tokenizer("Estado operativo del sistema:", return_tensors="pt").to(next(motor.model.parameters()).device)
    perfil_v2 = LayerProbe.sondar_modelo(
        motor.model,
        {"input_ids": entrada_sonda["input_ids"]},
        inicio_ratio=0.12,
        corte_ratio=0.70,
        presion_relativa=0.45,
    )

    # 1. Telemetria: ONP-v1 + calibracion Deep-Target en L1 (solo split train 80%)
    ruta_tel = ROOT / "artifacts" / "cartucho_telemetria_v1.pt"
    n_lat_tel = _leer_num_latents_cartucho(ruta_tel, default=1)
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=12)
    adap_tel = AdaptadorTelemetria(motor, num_latents=n_lat_tel)
    cal_tel = CalibradorCartuchos(motor, adap_tel.proyector)
    cal_tel.cargar_cartucho(ruta_tel)

    adap_tel_deep = AdaptadorTelemetria(motor, num_latents=1)
    x_tel_tr, txt_tel_tr = _filtrar_split_train(x_tel, txt_tel, len(ACCIONES_TELEMETRIA), 12)
    met_tel_deep = CalibradorCartuchos(motor, adap_tel_deep.proyector).entrenar_cartucho_profundo(
        x_tel_tr, txt_tel_tr, perfil=perfil_v2, epochs=240, lr=2e-3, val_ratio=0.0
    )
    print(f"[Deep-Target Telemetria L{perfil_v2.capa_inicio}] Alineacion train: {met_tel_deep['alineacion_train']}")

    evaluar_modalidad(
        "Telemetria Fisica -> Diagnostico",
        motor,
        adap_tel,
        adap_tel.codificar_senal,
        x_tel,
        txt_tel,
        ACCIONES_TELEMETRIA,
        presion_onp_v2=0.45,
        proyector_deep=adap_tel_deep.proyector,
        max_pasadas_v2=4,
    )

    # 2. Vision: ONP-v1 + calibracion Deep-Target en L1 (solo split train 80%)
    ruta_vis = ROOT / "artifacts" / "cartucho_vision_v1.pt"
    n_lat_vis = _leer_num_latents_cartucho(ruta_vis, default=1)
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=12)
    adap_vis = AdaptadorVision(motor, num_latents=n_lat_vis)
    cal_vis = CalibradorCartuchos(motor, adap_vis.proyector)
    cal_vis.cargar_cartucho(ruta_vis)

    adap_vis_deep = AdaptadorVision(motor, num_latents=1)
    x_vis_tr, txt_vis_tr = _filtrar_split_train(x_vis, txt_vis, len(ACCIONES_VISION), 12)
    met_vis_deep = CalibradorCartuchos(motor, adap_vis_deep.proyector).entrenar_cartucho_profundo(
        x_vis_tr, txt_vis_tr, perfil=perfil_v2, epochs=240, lr=2e-3, val_ratio=0.0
    )
    print(f"[Deep-Target Vision L{perfil_v2.capa_inicio}]     Alineacion train: {met_vis_deep['alineacion_train']}")

    evaluar_modalidad(
        "Vision Interfaz -> Estado",
        motor,
        adap_vis,
        lambda img_t, num_steps=12: _codificar_tensor_vision(adap_vis, img_t, num_steps),
        x_vis,
        txt_vis,
        ACCIONES_VISION,
        presion_onp_v2=0.45,
        proyector_deep=adap_vis_deep.proyector,
        max_pasadas_v2=4,
    )

if __name__ == "__main__":
    main()
