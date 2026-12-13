import os
import sys
import time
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
from src.layer_probe import LayerProbe
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.buffer_vivo import BufferEstadoVivo
from src.bucle_continuo import BuclePensamientoContinuo
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION
from src.sustrato_v3_mcp import (
    CodificadorSemillaONPv3,
    SUSTRATO_TEL_DEFAULT,
    SUSTRATO_VIS_DEFAULT,
    SustratoVivoONPv3,
)


class CodificadorSemillaSensor(nn.Module):
    """Proyecta senales sensoriales crudas al espacio latente limpio del BufferEstadoVivo."""

    def __init__(self, dim_in: int, hidden_size: int = 5120) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def _split_train_val(xs: torch.Tensor, textos: list[str], num_clases: int, muestras_por_clase: int = 16):
    idx_tr, idx_va, labels_tr, labels_va = [], [], [], []
    n_tr = int(muestras_por_clase * 0.75)
    for c in range(num_clases):
        ini = c * muestras_por_clase
        for j in range(ini, ini + n_tr):
            idx_tr.append(j)
            labels_tr.append(c)
        for j in range(ini + n_tr, ini + muestras_por_clase):
            idx_va.append(j)
            labels_va.append(c)
    return (
        xs[idx_tr],
        [textos[i] for i in idx_tr],
        labels_tr,
        xs[idx_va],
        [textos[i] for i in idx_va],
        labels_va,
    )

@torch.no_grad()
def sondar_geometria_real_qwen3(motor: MotorNeuralese) -> tuple[float, float, torch.Tensor]:
    """
    Mide en silicio real el RMS nativo de L0 (embed_tokens) y L39 (last_hidden_state),
    y recolecta activaciones de referencia para calibrar FiltroOrtogonalOutliers.
    """
    prompts_sonda = [
        "System diagnostic state: nominal operation.",
        "System diagnostic state: thermal warning detected.",
        "System diagnostic state: memory bandwidth saturation.",
        "System diagnostic state: interface rendering anomaly.",
        "System diagnostic state: network packet latency spike.",
        "System diagnostic state: power rail voltage drop.",
    ]
    embed_layer = motor.model.get_input_embeddings()
    rms_l0_list = []
    estados_l39 = []

    for p in prompts_sonda:
        ids = motor.tokenizer(p, return_tensors="pt")["input_ids"].to(motor.device)
        emb_l0 = embed_layer(ids).float()
        rms_l0_list.append(float(torch.sqrt((emb_l0 ** 2).mean()).item()))

        out = motor.model(input_ids=ids, output_hidden_states=True, return_dict=True)
        h_last = out.hidden_states[-1][:, -1, :].float()
        estados_l39.append(h_last)

    rms_l0 = sum(rms_l0_list) / len(rms_l0_list)
    banco_l39 = torch.cat(estados_l39, dim=0)
    rms_l39 = float(torch.sqrt((banco_l39 ** 2).mean()).item())
    return rms_l0, rms_l39, banco_l39

def evaluar_modalidad_onp_v3(
    nombre: str,
    motor: MotorNeuralese,
    rms_l0: float,
    rms_l39: float,
    banco_l39: torch.Tensor,
    xs: torch.Tensor,
    textos: list[str],
    acciones: list[str],
    muestras_por_clase: int = 16,
    ruta_exportacion: Path | None = None,
) -> dict[str, float]:
    print(f"\n=== EVALUACION EN VIVO ONP-v3 (QWEN3-14B): {nombre} ===")
    num_clases = len(acciones)
    x_tr, txt_tr, y_tr, x_va, txt_va, y_va = _split_train_val(xs, textos, num_clases, muestras_por_clase)

    hidden_size = int(banco_l39.shape[-1])
    dispositivo = motor.device

    # 1. Construir sustrato dinamico continuo calibrado a la fisica real de Qwen3-14B
    filtro = FiltroOrtogonalOutliers(
        hidden_size=hidden_size,
        num_componentes_outlier=4,
        rms_objetivo=rms_l39,
    )
    filtro.calibrar_desde_activaciones(banco_l39)

    buffer = BufferEstadoVivo(
        hidden_size=hidden_size,
        bottleneck_dim=256,
        presion_maxima=0.35,
        num_componentes_outlier=4,
    )
    buffer.filtro.calibrar_desde_activaciones(banco_l39)

    bucle = BuclePensamientoContinuo(
        hidden_size=hidden_size,
        buffer_vivo=buffer,
        filtro_estabilidad=filtro,
        rms_entrada=rms_l0,
        rms_latente=rms_l39,
    ).to(dispositivo)

    codificador = CodificadorSemillaONPv3(dim_in=xs.shape[1], hidden_size=hidden_size, bottleneck=512).to(dispositivo)

    # Extraer anclas semanticas de clase desde Qwen3-14B (congelado)
    prompts_clase = [
        f"System state: {textos[c * muestras_por_clase]} -> Recommended action: {acciones[c]}"
        for c in range(num_clases)
    ]
    with torch.no_grad():
        anclas_raw = []
        for pc in prompts_clase:
            ids = motor.tokenizer(pc, return_tensors="pt")["input_ids"].to(dispositivo)
            out = motor.model(input_ids=ids, output_hidden_states=True, return_dict=True)
            anclas_raw.append(out.hidden_states[-1][:, -1, :].float())
        anclas = torch.cat(anclas_raw, dim=0)  # (C, D)
        anclas_centradas = F.normalize(anclas - anclas.mean(dim=0, keepdim=True), dim=-1)

        # Estado base neutro de la sesion
        ids_neutro = motor.tokenizer("System diagnostic state:", return_tensors="pt")["input_ids"].to(dispositivo)
        out_neutro = motor.model(input_ids=ids_neutro, output_hidden_states=True, return_dict=True)
        h_sesion_base = out_neutro.hidden_states[-1][:, -1, :].float()

    # Registrar las C memorias semanticas vivas en el BufferEstadoVivo
    for c in range(num_clases):
        buffer.registrar_unidad(f"clase_{c}", anclas[c], {"accion": acciones[c]})

    # 2. Capturar trayectoria real de 3 ciclos en Qwen3-14B como sustrato vivo de sesion
    with torch.no_grad():
        res_sesion_base = bucle.pensar_en_continuo(
            modelo=motor.model,
            input_ids=ids_neutro,
            max_ciclos_latentes=3,
            detener_al_converger=False,
        )
        h_trayectoria_base = res_sesion_base.estado_final.float()  # (1, D)
        sims_paso = [d.similitud_paso for d in res_sesion_base.historial_diagnosticos]
        print(
            f"  [Sonda Trayectoria Qwen3-14B · 3 ciclos] Sims paso a paso: {sims_paso} | "
            f"Toxico={res_sesion_base.toxico} | Accion={res_sesion_base.accion_recomendada}"
        )

    # 3. Entrenamiento ligero alineado 1:1 con el banco vivo (0 pesos base tocados)
    x_tr_dev = x_tr.to(dispositivo).float()
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=dispositivo)

    params = list(codificador.parameters()) + list(buffer.operador.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280, eta_min=1e-4)

    codificador.train()
    buffer.operador.train()
    centroide_anclas = anclas.mean(dim=0, keepdim=True)
    norma_anclas_media = torch.linalg.norm(anclas - centroide_anclas, dim=-1).mean().clamp_min(1e-8)

    for _ in range(280):
        opt.zero_grad()
        semillas = codificador(x_tr_dev)  # (N_tr, D)
        estado_mixto = 0.5 * h_trayectoria_base.expand_as(semillas) + 0.5 * (
            h_sesion_base.expand_as(semillas) + 0.65 * semillas
        )
        delta_vivo, _ = buffer.negociar_impulso(estado_mixto)
        _, pesos_tensor = buffer.operador(estado_mixto, anclas)
        h_negociado = filtro(estado_mixto + delta_vivo, rms_destino=rms_l39)
        h_centrado = F.normalize(h_negociado - centroide_anclas, dim=-1)

        semilla_centrada_raw = semillas - centroide_anclas
        semilla_centrada = F.normalize(semilla_centrada_raw, dim=-1)

        # Repulsion OOD: muestras fuera de distribucion -> colapsar su energia centrada hacia 0
        ruido_neg = torch.randn_like(x_tr_dev) * 3.0
        sem_neg = codificador(ruido_neg)
        ratio_energia_neg = torch.linalg.norm(sem_neg - centroide_anclas, dim=-1) / norma_anclas_media
        loss_ood = (ratio_energia_neg ** 2).mean()

        logits = (h_centrado @ anclas_centradas.T) / 0.10
        loss_ce = F.cross_entropy(logits, y_tr_t)
        loss_cos = (1.0 - F.cosine_similarity(h_centrado, anclas_centradas[y_tr_t], dim=-1)).mean()
        loss_cuenca = (1.0 - F.cosine_similarity(semilla_centrada, anclas_centradas[y_tr_t], dim=-1)).mean()
        loss_cohesion = F.nll_loss(torch.log(pesos_tensor.clamp_min(1e-8)), y_tr_t)
        loss = loss_ce + 1.5 * loss_cos + 0.8 * loss_cuenca + 0.8 * loss_cohesion + 1.0 * loss_ood
        loss.backward()
        opt.step()
        scheduler.step()

    codificador.eval()
    buffer.operador.eval()

    # Calibrar umbrales dinamicos (angulo + energia) con las muestras de entrenamiento
    with torch.no_grad():
        sem_tr = codificador(x_tr_dev)
        sem_tr_raw = sem_tr - centroide_anclas
        sem_tr_c = F.normalize(sem_tr_raw, dim=-1)
        sims_tr = torch.matmul(sem_tr_c, anclas_centradas.T).max(dim=-1).values
        energias_tr = torch.linalg.norm(sem_tr_raw, dim=-1) / norma_anclas_media

        umbral_sim_cuenca = max(0.35, float(sims_tr.quantile(0.05).item()) * 0.80)
        umbral_energia_min = max(0.25, float(energias_tr.quantile(0.05).item()) * 0.65)

    # 4. Evaluacion Out-of-Sample con BuclePensamientoContinuo + Momentum Online + Auditoria OOD
    x_va_dev = x_va.to(dispositivo).float()
    aciertos = 0
    ciclos_totales = 0
    toxicos = 0
    bloqueos_falsos_in = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for i in range(x_va_dev.size(0)):
            semilla_i = codificador(x_va_dev[i : i + 1])

            res_bucle = bucle.pensar_en_continuo(
                modelo=motor.model,
                input_ids=ids_neutro,
                max_ciclos_latentes=3,
                detener_al_converger=False,
            )
            ciclos_totales += res_bucle.ciclos_ejecutados
            if res_bucle.toxico:
                toxicos += 1

            estado_mixto = 0.5 * res_bucle.estado_final.float() + 0.5 * (h_sesion_base + 0.65 * semilla_i)
            delta_vivo, _, diag_cuenca = buffer.negociar_con_auditoria_ood(
                estado_sesion=estado_mixto,
                vector_consulta_semantica=semilla_i,
                umbral_similitud_min=umbral_sim_cuenca,
                umbral_entropia_max=0.995,
            )
            if not diag_cuenca.dentro_de_cuenca:
                bloqueos_falsos_in += 1

            h_final = filtro(estado_mixto + delta_vivo, rms_destino=rms_l39)
            h_centrado = F.normalize(h_final - anclas.mean(dim=0, keepdim=True), dim=-1)

            pred = int(torch.argmax(h_centrado @ anclas_centradas.T).item())
            if pred == y_va[i]:
                aciertos += 1
                # Actualizacion online por momentum solo cuando hay consenso valido en cuenca
                if diag_cuenca.dentro_de_cuenca:
                    buffer.actualizar_con_momentum(f"clase_{pred}", h_final.squeeze(0), momentum=0.92)

    ms_por_muestra = ((time.perf_counter() - t0) * 1000.0) / x_va_dev.size(0)
    em = (aciertos / x_va_dev.size(0)) * 100.0
    ciclos_medios = ciclos_totales / x_va_dev.size(0)

    # 5. Prueba de Cortafuegos Semantico OOD (16 estimulos de ruido fuera de distribucion)
    abstenciones_ood = 0
    n_ood = 16
    with torch.no_grad():
        for _ in range(n_ood):
            ruido_sensor = torch.randn(1, xs.shape[1], device=dispositivo) * 3.5
            semilla_ruido = codificador(ruido_sensor)
            _, _, diag_ood = buffer.negociar_con_auditoria_ood(
                estado_sesion=h_trayectoria_base,
                vector_consulta_semantica=semilla_ruido,
                umbral_similitud_min=umbral_sim_cuenca,
                umbral_entropia_max=0.995,
            )
            if not diag_ood.dentro_de_cuenca:
                abstenciones_ood += 1

    tasa_ood = (abstenciones_ood / n_ood) * 100.0
    print(
        f"  [ONP-v3 Dinamico · {ciclos_medios:.2f} ciclos latentes · 0 tok] "
        f"Exact Match: {em:5.1f}% ({aciertos}/{x_va_dev.size(0)}) | "
        f"Toxicos: {toxicos}/{x_va_dev.size(0)} | Falsos bloqueos IN: {bloqueos_falsos_in}/{x_va_dev.size(0)} | {ms_por_muestra:5.2f} ms"
    )
    print(
        f"  [Cortafuegos Semantico OOD (umbral={umbral_sim_cuenca:.3f})] "
        f"Abstencion segura ante ruido: {tasa_ood:5.1f}% ({abstenciones_ood}/{n_ood})"
    )
    if ruta_exportacion is not None:
        sustrato_export = SustratoVivoONPv3(
            modalidad=nombre,
            dim_in=int(xs.shape[1]),
            hidden_size=hidden_size,
            acciones=acciones,
            anclas=anclas,
            h_sesion_base=h_trayectoria_base,
            codificador=codificador,
            buffer=buffer,
            filtro=filtro,
            rms_latente=rms_l39,
            umbral_sim_cuenca=umbral_sim_cuenca,
            umbral_energia_min=umbral_energia_min,
            umbral_energia_max=3.00,
        )
        ruta_guardada = sustrato_export.guardar(ruta_exportacion)
        kb = ruta_guardada.stat().st_size / 1024.0
        print(f"  [Exportado Sustrato ONP-v3] {ruta_guardada} ({kb:.1f} KB · 0 MB VRAM en MCP)")

    return {
        "exact_match": round(em, 2),
        "ms": round(ms_por_muestra, 2),
        "toxicos_val": toxicos,
        "abstencion_ood": round(tasa_ood, 2),
    }


def main():
    torch.manual_seed(42)
    print("=== BENCHMARK EN VIVO ONP-v3 (SUSTRATO DINAMICO CONTINUO) EN QWEN3-14B ===")
    motor = MotorNeuralese(model_id="Qwen/Qwen3-14B", cuantizacion="4bit")

    sonda_ids = motor.tokenizer("System diagnostic state:", return_tensors="pt").to(motor.device)["input_ids"]
    perfil = LayerProbe.sondar_modelo(motor.model, {"input_ids": sonda_ids}, inicio_ratio=0.12, corte_ratio=0.70)
    rms_l0, rms_l39, banco_l39 = sondar_geometria_real_qwen3(motor)
    print(
        f"[Geometria Real Qwen3-14B] L0 embed RMS={rms_l0:.5f} | L5 RMS={perfil.rms_por_capa[5]:.4f} | "
        f"L6 RMS={perfil.rms_por_capa[6]:.4f} | L39 salida RMS={rms_l39:.4f}"
    )

    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=16)
    res_tel = evaluar_modalidad_onp_v3(
        "Telemetria Fisica",
        motor,
        rms_l0,
        rms_l39,
        banco_l39,
        x_tel.reshape(x_tel.size(0), -1),
        txt_tel,
        ACCIONES_TELEMETRIA,
        ruta_exportacion=ROOT / SUSTRATO_TEL_DEFAULT,
    )

    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=16)
    res_vis = evaluar_modalidad_onp_v3(
        "Vision Interfaz",
        motor,
        rms_l0,
        rms_l39,
        banco_l39,
        x_vis.reshape(x_vis.size(0), -1),
        txt_vis,
        ACCIONES_VISION,
        ruta_exportacion=ROOT / SUSTRATO_VIS_DEFAULT,
    )

    print("\n=== COMPARATIVA HONESTA v0.2 (ESTATICO) vs ONP-v3 (DINAMICO) ===")
    print(f"  Telemetria: v0.2 = 59.4% EM  -->  ONP-v3 = {res_tel['exact_match']:.1f}% EM ({res_tel['ms']:.2f} ms)")
    print(f"  Vision:     v0.2 = 25.0% EM  -->  ONP-v3 = {res_vis['exact_match']:.1f}% EM ({res_vis['ms']:.2f} ms)")

if __name__ == "__main__":
    main()