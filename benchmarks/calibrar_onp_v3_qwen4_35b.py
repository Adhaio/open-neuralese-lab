import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.onp_bridge import ONPBridge
from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.puente_heterogeneo import PuenteAlineacionHeterogenea
from src.sustrato_v3_mcp import (
    CodificadorSemillaONPv3,
    SUSTRATO_TEL_DEFAULT,
    SUSTRATO_VIS_DEFAULT,
    SustratoVivoONPv3,
)
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION

def _split_train_val(xs: torch.Tensor, num_clases: int, muestras_por_clase: int = 16):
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
    return xs[idx_tr], labels_tr, xs[idx_va], labels_va

def calibrar_sustrato_qwen4(
    nombre: str,
    bridge: ONPBridge,
    xs: torch.Tensor,
    textos: list[str],
    acciones: list[str],
    ruta_salida: Path,
    ruta_sustrato_qwen3: Path | None = None,
    epochs: int = 280,
) -> dict[str, float]:
    num_clases = len(acciones)
    x_tr, y_tr, x_va, y_va = _split_train_val(xs, num_clases, muestras_por_clase=16)

    anclas_list = []
    for c in range(num_clases):
        prompt = f"System state: {textos[c * 16]} -> Recommended action: {acciones[c]}"
        emb = bridge.obtener_embedding_qwen4(prompt)
        if emb is None:
            raise RuntimeError(f"PolyStrata no devolvio embedding para: {prompt}")
        anclas_list.append(emb.detach().float().reshape(1, -1))
    anclas = torch.cat(anclas_list, dim=0)
    dim_qwen4 = int(anclas.shape[-1])
    rms_qwen4 = float(torch.sqrt((anclas ** 2).mean()).item())

    emb_neutro = bridge.obtener_embedding_qwen4("System diagnostic state:")
    h_base = emb_neutro.detach().float().reshape(1, dim_qwen4) if emb_neutro is not None else anclas.mean(dim=0, keepdim=True)

    # Puente heterogeneo opcional desde Qwen3-14B (5120d) -> Qwen 4 35B (dim_qwen4)
    sim_puente = 0.0
    if ruta_sustrato_qwen3 is not None and ruta_sustrato_qwen3.exists():
        s3 = SustratoVivoONPv3.cargar(ruta_sustrato_qwen3)
        if s3.anclas.shape[0] == anclas.shape[0]:
            puente = PuenteAlineacionHeterogenea(
                dim_emisor=s3.hidden_size,
                dim_receptor=dim_qwen4,
                bottleneck_dim=256,
                rms_destino=rms_qwen4,
            )
            sim_puente = puente.calibrar_pares(s3.anclas, anclas, pasos=120, lr=1e-2)
            print(f"  [Puente Heterogeneo Qwen3-14B ({s3.hidden_size}d) -> Qwen4 ({dim_qwen4}d)] Alineacion: {sim_puente:.4f}")

    k_out = max(1, min(4, num_clases // 3))
    filtro = FiltroOrtogonalOutliers(hidden_size=dim_qwen4, num_componentes_outlier=k_out, rms_objetivo=rms_qwen4)
    buffer = BufferEstadoVivo(hidden_size=dim_qwen4, bottleneck_dim=256, presion_maxima=0.35, num_componentes_outlier=k_out)
    if num_clases >= 6:
        filtro.calibrar_desde_activaciones(anclas)
        buffer.filtro.calibrar_desde_activaciones(anclas)
    for c in range(num_clases):
        buffer.registrar_unidad(f"clase_{c}", anclas[c], {"accion": acciones[c]})

    codificador = CodificadorSemillaONPv3(dim_in=int(xs.shape[1]), hidden_size=dim_qwen4, bottleneck=512)
    centroide = anclas.mean(dim=0, keepdim=True)
    anclas_centradas = F.normalize(anclas - centroide, dim=-1)
    norma_anclas_media = torch.linalg.norm(anclas - centroide, dim=-1).mean().clamp_min(1e-8)

    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    opt = torch.optim.AdamW(list(codificador.parameters()) + list(buffer.operador.parameters()), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    codificador.train()
    buffer.operador.train()
    for _ in range(epochs):
        opt.zero_grad()
        semillas = codificador(x_tr.float())
        estado_mixto = h_base.expand_as(semillas) + 0.65 * semillas
        delta_bruto, pesos_op = buffer.operador(estado_mixto, anclas)
        delta_limpio = buffer.filtro(delta_bruto, rms_destino=rms_qwen4 * 0.35)
        h_neg = filtro(estado_mixto + delta_limpio, rms_destino=rms_qwen4)
        h_centrado = F.normalize(h_neg - centroide, dim=-1)
        sem_centrada = F.normalize(semillas - centroide, dim=-1)

        # OOD universal: ruido gaussiano + sensores clavados
        neg_gauss = torch.randn_like(x_tr) * 3.0
        neg_const = torch.ones_like(x_tr) * 15.0
        sem_neg = codificador(torch.cat([neg_gauss, neg_const], dim=0))
        ratio_neg = torch.linalg.norm(sem_neg - centroide, dim=-1) / norma_anclas_media
        loss_ood = (ratio_neg ** 2).mean()

        loss_ce = F.cross_entropy((h_centrado @ anclas_centradas.T) / 0.10, y_tr_t)
        loss_cos = (1.0 - F.cosine_similarity(h_centrado, anclas_centradas[y_tr_t], dim=-1)).mean()
        loss_cuenca = (1.0 - F.cosine_similarity(sem_centrada, anclas_centradas[y_tr_t], dim=-1)).mean()
        loss_cohesion = F.nll_loss(torch.log(pesos_op.clamp_min(1e-8)), y_tr_t)
        loss = loss_ce + 1.5 * loss_cos + 0.8 * loss_cuenca + 0.5 * loss_cohesion + 1.0 * loss_ood
        loss.backward()
        opt.step()
        scheduler.step()
    codificador.eval()
    buffer.operador.eval()
    with torch.no_grad():
        sem_tr = codificador(x_tr.float()) - centroide
        sims_tr = torch.matmul(F.normalize(sem_tr, dim=-1), anclas_centradas.T).max(dim=-1).values
        energias_tr = torch.linalg.norm(sem_tr, dim=-1) / norma_anclas_media
        umbral_sim = max(0.35, float(sims_tr.quantile(0.05).item()) * 0.80)
        umbral_emin = max(0.25, float(energias_tr.quantile(0.05).item()) * 0.65)

    sustrato = SustratoVivoONPv3(
        modalidad=nombre,
        dim_in=int(xs.shape[1]),
        hidden_size=dim_qwen4,
        acciones=acciones,
        anclas=anclas,
        h_sesion_base=h_base,
        codificador=codificador,
        buffer=buffer,
        filtro=filtro,
        rms_latente=rms_qwen4,
        umbral_sim_cuenca=umbral_sim,
        umbral_energia_min=umbral_emin,
        umbral_energia_max=3.00,
    )

    aciertos = 0
    for i in range(x_va.size(0)):
        out_i = sustrato.inferir_continuo(x_va[i].tolist(), actualizar_memoria=False)
        if out_i.get("clase_id") == y_va[i] and out_i.get("estado") == "CONSENSO_LATENTE_VALIDO":
            aciertos += 1

    em = (aciertos / max(1, x_va.size(0))) * 100.0
    guardado = sustrato.guardar(ruta_salida)
    print(f"  [Qwen 4 35B · {nombre}] Exact Match Out-of-Sample: {em:5.1f}% ({aciertos}/{x_va.size(0)}) | Guardado: {guardado.name}")
    return {"exact_match": round(em, 2), "dim_qwen4": dim_qwen4, "sim_puente_qwen3": sim_puente}

def main() -> None:
    torch.manual_seed(42)
    bridge = ONPBridge("http://127.0.0.1:8080")
    print("=== CALIBRACION NATIVA ONP-v3 -> QWEN 4 35B (PolyStrata :8080 · 0 MB VRAM PyTorch) ===")
    if not bridge.polystrata_disponible():
        print("[AVISO] PolyStrata (:8080) esta apagado. Arranca run-qwen4-ud-q4_k_xl.bat (con --embeddings) y ejecuta este script.")
        sys.exit(0)

    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=16)
    calibrar_sustrato_qwen4(
        "Telemetria Fisica Qwen4",
        bridge,
        x_tel.reshape(x_tel.size(0), -1),
        txt_tel,
        ACCIONES_TELEMETRIA,
        ROOT / "artifacts" / "sustrato_telemetria_qwen4_onp_v3.pt",
        ruta_sustrato_qwen3=ROOT / SUSTRATO_TEL_DEFAULT,
    )

    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=16)
    calibrar_sustrato_qwen4(
        "Vision Interfaz Qwen4",
        bridge,
        x_vis.reshape(x_vis.size(0), -1),
        txt_vis,
        ACCIONES_VISION,
        ROOT / "artifacts" / "sustrato_vision_qwen4_onp_v3.pt",
        ruta_sustrato_qwen3=ROOT / SUSTRATO_VIS_DEFAULT,
    )

if __name__ == "__main__":
    main()