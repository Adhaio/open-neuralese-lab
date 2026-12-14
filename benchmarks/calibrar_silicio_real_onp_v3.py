import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.sustrato_v3_mcp import CodificadorSemillaONPv3, SUSTRATO_TEL_DEFAULT, SustratoVivoONPv3
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA
from benchmarks.capturar_y_evaluar_silicio_real import leer_sensor_rtx5070ti, normalizar_a_4_canales

def construir_dataset_hibrido_silicio_real(muestras_por_clase: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Combina las 8 clases fisicas base con los regimenes reales de workstation con LLM residente en VRAM."""
    xs_base, _ = construir_dataset_telemetria(muestras_por_clase)
    num_clases = len(ACCIONES_TELEMETRIA)
    xs_list, ys_list = [], []
    t = torch.linspace(0, 1, 16).unsqueeze(1)

    for c in range(num_clases):
        ini = c * muestras_por_clase
        for j in range(muestras_por_clase):
            serie = xs_base[ini + j].clone()
            # Mitad de las muestras de REPOSO_OK (c=0) e INFERENCIA_NORMAL (c=1) representan
            # workstation real con modelo MoE residente en VRAM (~93% VRAM)
            if c == 0 and j % 2 == 1:
                base_real = torch.tensor([0.931, 0.393, 0.090, 0.080], dtype=torch.float32)
                serie = torch.clamp(base_real + torch.randn(16, 4) * 0.015 + (t - 0.5) * 0.01, 0.0, 1.0)
            elif c == 1 and j % 2 == 1:
                base_inf = torch.tensor([0.935, 0.580, 0.620, 0.240], dtype=torch.float32)
                serie = torch.clamp(base_inf + torch.randn(16, 4) * 0.025 + (t - 0.5) * 0.02, 0.0, 1.0)
            xs_list.append(serie.reshape(-1))
            ys_list.append(c)

    return torch.stack(xs_list, dim=0), torch.tensor(ys_list, dtype=torch.long)

def main() -> None:
    torch.manual_seed(42)
    base_sustrato = SustratoVivoONPv3.cargar(SUSTRATO_TEL_DEFAULT)
    anclas = base_sustrato.anclas.clone()
    h_base = base_sustrato.h_sesion_base.clone()
    rms_lat = base_sustrato.rms_latente
    hidden_size = base_sustrato.hidden_size
    num_clases = len(ACCIONES_TELEMETRIA)

    m_clase = 24
    xs, ys = construir_dataset_hibrido_silicio_real(muestras_por_clase=m_clase)
    n_tr = 16
    idx_tr, idx_va = [], []
    for c in range(num_clases):
        ini = c * m_clase
        idx_tr.extend(range(ini, ini + n_tr))
        idx_va.extend(range(ini + n_tr, ini + m_clase))

    x_tr, y_tr = xs[idx_tr], ys[idx_tr]
    x_va, y_va = xs[idx_va], ys[idx_va]

    k_out = 2
    filtro = FiltroOrtogonalOutliers(hidden_size=hidden_size, num_componentes_outlier=k_out, rms_objetivo=rms_lat)
    buffer = BufferEstadoVivo(hidden_size=hidden_size, bottleneck_dim=256, presion_maxima=0.35, num_componentes_outlier=k_out)
    filtro.calibrar_desde_activaciones(anclas)
    buffer.filtro.calibrar_desde_activaciones(anclas)
    for c in range(num_clases):
        buffer.registrar_unidad(f"clase_{c}", anclas[c], {"accion": ACCIONES_TELEMETRIA[c]})

    codificador = CodificadorSemillaONPv3(dim_in=64, hidden_size=hidden_size, bottleneck=512)
    centroide = anclas.mean(dim=0, keepdim=True)
    anclas_centradas = F.normalize(anclas - centroide, dim=-1)
    norma_anclas_media = torch.linalg.norm(anclas - centroide, dim=-1).mean().clamp_min(1e-8)

    opt = torch.optim.AdamW(list(codificador.parameters()) + list(buffer.operador.parameters()), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280, eta_min=1e-4)

    codificador.train()
    buffer.operador.train()
    for _ in range(280):
        opt.zero_grad()
        semillas = codificador(x_tr)
        estado_mixto = h_base.expand_as(semillas) + 0.65 * semillas
        delta_bruto, pesos_op = buffer.operador(estado_mixto, anclas)
        delta_limpio = buffer.filtro(delta_bruto, rms_destino=rms_lat * 0.35)
        h_neg = filtro(estado_mixto + delta_limpio, rms_destino=rms_lat)
        h_centrado = F.normalize(h_neg - centroide, dim=-1)
        sem_centrada = F.normalize(semillas - centroide, dim=-1)

        neg_gauss = torch.randn_like(x_tr) * 3.0
        neg_const = torch.ones_like(x_tr) * 15.0
        sem_neg = codificador(torch.cat([neg_gauss, neg_const], dim=0))
        ratio_neg = torch.linalg.norm(sem_neg - centroide, dim=-1) / norma_anclas_media
        loss_ood = (ratio_neg ** 2).mean()

        loss_ce = F.cross_entropy((h_centrado @ anclas_centradas.T) / 0.10, y_tr)
        loss_cos = (1.0 - F.cosine_similarity(h_centrado, anclas_centradas[y_tr], dim=-1)).mean()
        loss_cuenca = (1.0 - F.cosine_similarity(sem_centrada, anclas_centradas[y_tr], dim=-1)).mean()
        loss_cohesion = F.nll_loss(torch.log(pesos_op.clamp_min(1e-8)), y_tr)
        loss = loss_ce + 1.5 * loss_cos + 0.8 * loss_cuenca + 0.5 * loss_cohesion + 1.0 * loss_ood
        loss.backward()
        opt.step()
        scheduler.step()

    codificador.eval()
    buffer.operador.eval()
    with torch.no_grad():
        sem_tr = codificador(x_tr) - centroide
        sims_tr = torch.matmul(F.normalize(sem_tr, dim=-1), anclas_centradas.T).max(dim=-1).values
        energias_tr = torch.linalg.norm(sem_tr, dim=-1) / norma_anclas_media
        umbral_sim = max(0.35, float(sims_tr.quantile(0.05).item()) * 0.80)
        umbral_emin = max(0.25, float(energias_tr.quantile(0.05).item()) * 0.65)

    sustrato_real = SustratoVivoONPv3(
        modalidad="telemetria_silicio_real",
        dim_in=64,
        hidden_size=hidden_size,
        acciones=ACCIONES_TELEMETRIA,
        anclas=anclas,
        h_sesion_base=h_base,
        codificador=codificador,
        buffer=buffer,
        filtro=filtro,
        rms_latente=rms_lat,
        umbral_sim_cuenca=umbral_sim,
        umbral_energia_min=umbral_emin,
        umbral_energia_max=3.00,
    )

    # 1. Validacion Out-of-Sample hibrida (N=64)
    ok_va = sum(
        1 for i in range(x_va.size(0))
        if (r := sustrato_real.inferir_continuo(x_va[i].tolist()))["estado"] == "CONSENSO_LATENTE_VALIDO" and r["clase_id"] == int(y_va[i])
    )
    # 2. Validacion OOD (N=128)
    fa_ood = sum(
        1 for i in range(128)
        if sustrato_real.inferir_continuo(((torch.randn(64) * 3.0) if i % 2 == 0 else torch.empty(64).uniform_(-4.0, 4.0)).tolist())["estado"] != "ABSTENCION_SEGURA"
    )
    # 3. Prueba en vivo real contra la RTX 5070 Ti ahora mismo (16 lecturas reales -> vector 64D)
    serie_viva = []
    for _ in range(16):
        s_raw = leer_sensor_rtx5070ti()
        serie_viva.extend(normalizar_a_4_canales(s_raw, dt_ms=8.0))
    diag_vivo = sustrato_real.inferir_continuo(serie_viva)

    destino = sustrato_real.guardar(ROOT / "artifacts" / "sustrato_telemetria_silicio_real_onp_v3.pt")
    print(f"=== PILAR 1 COMPLETADO: SUSTRATO HIBRIDO SILICIO REAL (0 MB VRAM) ===")
    print(f"  Artefacto guardado: {destino.name} | umbral_sim={umbral_sim:.4f} | energia=[{umbral_emin:.4f}, 3.0]")
    print(f"  Validacion Out-of-Sample (N={x_va.size(0)}): EM = {ok_va*100/x_va.size(0):.1f}% ({ok_va}/{x_va.size(0)}) | FAR OOD = {fa_ood*100/128:.2f}%")
    print(f"  Lectura en vivo RTX 5070 Ti ahora mismo -> estado={diag_vivo['estado']} | accion={diag_vivo.get('accion_recomendada', diag_vivo.get('tipo_rechazo'))} | confianza={diag_vivo['confianza_cuenca']:.4f} | latencia={diag_vivo['latencia_ms']}ms")

if __name__ == "__main__":
    main()
