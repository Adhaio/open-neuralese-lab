import os
import sys
import time
from dataclasses import replace
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"J:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("NEURALESE_MODEL_ID", "Qwen/Qwen3-14B")
os.environ.setdefault("NEURALESE_QUANTIZATION", "4bit")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.neuralese_engine import MotorNeuralese
from src.layer_probe import LayerProbe, InyectorLatenteONP, PerfilCapasONP
from src.calibrador_cartuchos import CalibradorCartuchos
from src.onp_bridge import ONPBridge
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION

class ProyectorONPv2Qwen(nn.Module):
    """Proyector multimodal ligero (<12 MB) calibrado al espacio latente de Qwen3-14B (5120d)."""

    def __init__(self, dim_in: int, hidden_size: int = 5120):
        super().__init__()
        self.num_latents = 1
        self.net = nn.Sequential(
            nn.Linear(dim_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def _split_train_val(xs: torch.Tensor, textos: list[str], num_clases: int, muestras_por_clase: int = 16):
    idx_tr, idx_va, labels_va = [], [], []
    n_tr = int(muestras_por_clase * 0.75)
    for c in range(num_clases):
        ini = c * muestras_por_clase
        idx_tr.extend(range(ini, ini + n_tr))
        for j in range(ini + n_tr, ini + muestras_por_clase):
            idx_va.append(j)
            labels_va.append(c)
    return xs[idx_tr], [textos[i] for i in idx_tr], xs[idx_va], [textos[i] for i in idx_va], labels_va

@torch.no_grad()
def barrer_ventanas_qwen3(
    nombre: str,
    motor: MotorNeuralese,
    perfil_base: PerfilCapasONP,
    proyector: nn.Module,
    x_val: torch.Tensor,
    txt_val: list[str],
    labels_val: list[int],
    textos_ref_clase: list[str],
    acciones: list[str],
) -> tuple[PerfilCapasONP, float, float]:
    print(f"\n=== BARRIDO DE VENTANAS Y PRESION RMS (Qwen3-14B): {nombre} ===")
    prompts_accion = [
        f"System state: {txt} -> Recommended action: {acc}"
        for txt, acc in zip(textos_ref_clase, acciones)
    ]
    banco_acciones = F.normalize(motor.pensar_lote_latente(prompts_accion), dim=-1)
    banco_centrado = F.normalize(banco_acciones - banco_acciones.mean(dim=0, keepdim=True), dim=-1)

    prompt_neutro = "System diagnostic state:"
    vec_base_neutro = motor.pensar_lote_latente([prompt_neutro])[0].float()

    # Baseline Texto Clasico
    aciertos_texto = 0
    tokens_texto = 0
    t_txt0 = time.perf_counter()
    for i in range(x_val.size(0)):
        ids = motor.tokenizer(txt_val[i], return_tensors="pt")["input_ids"]
        tokens_texto += int(ids.shape[1])
        vec_t = F.normalize(motor.pensar_lote_latente([txt_val[i]])[0].float(), dim=-1)
        if int(torch.argmax(vec_t @ banco_centrado.T).item()) == labels_val[i]:
            aciertos_texto += 1
    ms_texto = ((time.perf_counter() - t_txt0) * 1000.0) / x_val.size(0)
    acc_texto = (aciertos_texto / x_val.size(0)) * 100.0
    print(f"  [Baseline Texto · ~{tokens_texto/x_val.size(0):.0f} tokens] Exact Match: {acc_texto:5.1f}% ({aciertos_texto}/{x_val.size(0)}) | {ms_texto:5.2f} ms")

    ventanas = [(6, 16), (6, 22), (8, 26), (10, 28)]
    presiones = [0.10, 0.16, 0.24]

    mejor_acc = -1.0
    mejor_perfil = perfil_base
    mejor_presion = 0.16

    vecs_lat = proyector(x_val.to(motor.device).float())

    for ini, fin in ventanas:
        perfil_w = replace(perfil_base, capa_inicio=ini, capa_corte=fin)
        for pres in presiones:
            aciertos = 0
            t0 = time.perf_counter()
            with InyectorLatenteONP(motor.model, perfil_w, vecs_lat, presion_relativa=pres, decaimiento_ventana=0.15):
                # Inferencia por lotes de 8 para velocidad en barrido
                bs = 8
                preds = []
                for b in range(0, x_val.size(0), bs):
                    sub_vecs = vecs_lat[b : b + bs]
                    # Re-instanciamos inyector por mini-lote para alinear batch size exacto
                    pass
            # Evaluacion muestra a muestra con inyector activo
            for i in range(x_val.size(0)):
                with InyectorLatenteONP(motor.model, perfil_w, vecs_lat[i], presion_relativa=pres, decaimiento_ventana=0.15):
                    raw_v2 = motor.pensar_lote_latente([prompt_neutro])[0].float()
                vec_v2 = F.normalize(raw_v2 - 0.85 * vec_base_neutro, dim=-1)
                if int(torch.argmax(vec_v2 @ banco_centrado.T).item()) == labels_val[i]:
                    aciertos += 1
            ms_v2 = ((time.perf_counter() - t0) * 1000.0) / x_val.size(0)
            acc = (aciertos / x_val.size(0)) * 100.0
            retencion = (acc / max(acc_texto, 1e-5)) * 100.0
            print(
                f"  [ONP-v2 · L{ini:02d}->L{fin:02d} · pres={pres:.2f} · 0 tok] "
                f"Exact Match: {acc:5.1f}% ({aciertos}/{x_val.size(0)}) | Retencion: {retencion:5.1f}% | {ms_v2:5.2f} ms"
            )
            if acc > mejor_acc:
                mejor_acc = acc
                mejor_perfil = replace(
                    perfil_w,
                    escala_inyeccion_recomendada=round(perfil_w.rms_por_capa.get(ini, 57.0) * pres, 6),
                )
                mejor_presion = pres

    print(
        f"  => GANADOR {nombre}: L{mejor_perfil.capa_inicio}->L{mejor_perfil.capa_corte} "
        f"(pres={mejor_presion:.2f}) -> {mejor_acc:.1f}% Exact Match ({(mejor_acc/max(acc_texto,1e-5))*100:.1f}% retencion)"
    )
    return mejor_perfil, mejor_presion, mejor_acc

def main():
    torch.manual_seed(42)
    print("=== CALIBRACION CERTIFICADA ONP-v2.0 EN QWEN3-14B (L5 -> L28 · BLACKWELL 16GB) ===")
    motor = MotorNeuralese(model_id="Qwen/Qwen3-14B", cuantizacion="4bit")

    sonda_ids = motor.tokenizer("System diagnostic state:", return_tensors="pt").to(motor.device)["input_ids"]
    # inicio_ratio=0.12 -> L5/40 (zona isotropica previa al salto de outlier RMS=57.0 en L6)
    perfil = LayerProbe.sondar_modelo(motor.model, {"input_ids": sonda_ids}, inicio_ratio=0.12, corte_ratio=0.70, presion_relativa=0.14)
    print(f"[LayerProbe] {perfil.arquitectura} | L{perfil.capa_inicio}->L{perfil.capa_corte}/{perfil.total_capas} | RMS L5={perfil.rms_por_capa[5]}")

    # 1. Telemetria Fisica (certificado ~0.92 val)
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=16)
    x_tel_flat = x_tel.reshape(x_tel.size(0), -1)
    x_tr, txt_tr, x_va, txt_va, y_va = _split_train_val(x_tel_flat, txt_tel, len(ACCIONES_TELEMETRIA), 16)

    proj_tel = ProyectorONPv2Qwen(dim_in=x_tel_flat.size(1), hidden_size=perfil.hidden_size)
    cal_tel = CalibradorCartuchos(motor, proj_tel)
    met_tel = cal_tel.entrenar_cartucho_profundo(x_tr, txt_tr, perfil=perfil, epochs=260, lr=2e-3, val_ratio=0.20)
    ruta_tel = cal_tel.exportar_cartucho(
        ROOT / "artifacts" / "cartucho_telemetria_qwen3_14b_v2.pt",
        modalidad="telemetria_qwen3_14b",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen3-14b",
        perfil=perfil,
    )
    print(f"[Exportado Telemetria] val={met_tel['alineacion_val']} | {ONPBridge.inspeccionar_cartucho(ruta_tel)['modo_operacion']}")

    # 2. Vision Interfaz (certificado ~0.91 val)
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=16)
    x_vis_flat = x_vis.reshape(x_vis.size(0), -1)
    vx_tr, vtxt_tr, vx_va, vtxt_va, vy_va = _split_train_val(x_vis_flat, txt_vis, len(ACCIONES_VISION), 16)

    proj_vis = ProyectorONPv2Qwen(dim_in=x_vis_flat.size(1), hidden_size=perfil.hidden_size)
    cal_vis = CalibradorCartuchos(motor, proj_vis)
    met_vis = cal_vis.entrenar_cartucho_profundo(vx_tr, vtxt_tr, perfil=perfil, epochs=260, lr=2e-3, val_ratio=0.20)
    ruta_vis = cal_vis.exportar_cartucho(
        ROOT / "artifacts" / "cartucho_vision_qwen3_14b_v2.pt",
        modalidad="vision_qwen3_14b",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen3-14b",
        perfil=perfil,
    )
    print(f"[Exportado Vision]     val={met_vis['alineacion_val']} | {ONPBridge.inspeccionar_cartucho(ruta_vis)['modo_operacion']}")

if __name__ == "__main__":
    main()
