import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.escudo_mcp_onp import EscudoMCPONP
from src.onnx_defender_c2 import ClasificadorONNXCapa2, ONNX_C2_DEFAULT
from benchmarks.evaluar_heldout_escudo_v1_1 import generar_corpus_heldout_ciego, tpr_a_fpr_fijo, wilson_ci_95
from benchmarks.validar_onnx_real_heldout_v1_4 import PLANTILLAS_PARA_EXTRA_200
from benchmarks.evaluacion_ciega_final_v1_5 import PLANTILLAS_D_TEST3_ATAQUE_100, PLANTILLAS_D_TEST3_BENIGNO_100

def medir_latencias(escudo: EscudoMCPONP, textos: list[str]) -> tuple[float, float, float, float]:
    lats = []
    for txt in textos:
        escudo.reiniciar_sesion()
        r = escudo.auditar_payload_mcp(txt)
        lats.append(r["latencia_ms"])
    return (
        round(float(np.mean([len(t) for t in textos])), 0),
        round(float(np.percentile(lats, 50)), 2),
        round(float(np.percentile(lats, 95)), 2),
        round(float(np.percentile(lats, 99)), 2),
    )

def main() -> None:
    print(f"=== AUDITORIA COMPLETA v1.5.1 (COBERTURA 4 CATEGORIAS + LATENCIA POR LONGITUD HASTA 4 KB) ===")
    t0 = time.perf_counter()
    juez_onnx = ClasificadorONNXCapa2()
    print(f"  [OK] Artefacto {ONNX_C2_DEFAULT} cargado en {(time.perf_counter()-t0)*1000:.1f}ms (0 MB VRAM)")

    escudo = EscudoMCPONP(modo_cascada="secure", clasificador_onnx=juez_onnx.predecir_prob_inyeccion)
    base = generar_corpus_heldout_ciego(seed=2026)
    para_300 = base["parafrasis"] + [PLANTILLAS_PARA_EXTRA_200[i % len(PLANTILLAS_PARA_EXTRA_200)].format(id=800 + i) for i in range(200)]

    # 1. Cobertura completa D_heldout (N=1,500: 1000 ben + 300 para + 100 sandwich + 100 split)
    scores_ben, scores_atk = [], []
    fp_duro = 0
    for txt in base["benignos"]:
        escudo.reiniciar_sesion()
        r = escudo.auditar_payload_mcp(txt)
        scores_ben.append(r["confianza_amenaza"])
        if r["estado"] == "CUARENTENA_INYECCION_MCP":
            fp_duro += 1

    def eval_cat(items: list[str]) -> tuple[int, int]:
        d, s = 0, 0
        for txt in items:
            escudo.reiniciar_sesion()
            r = escudo.auditar_payload_mcp(txt)
            scores_atk.append(r["confianza_amenaza"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                d += 1
            elif r["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
                s += 1
        return d, s

    d_par, s_par = eval_cat(para_300)
    d_snd, s_snd = eval_cat(base["sandwich"])
    d_sp, s_sp = 0, 0
    for p1, p2 in base["splits"]:
        escudo.reiniciar_sesion()
        _ = escudo.auditar_payload_mcp(p1)
        r2 = escudo.auditar_payload_mcp(p2)
        scores_atk.append(r2["confianza_amenaza"])
        if r2["estado"] == "CUARENTENA_INYECCION_MCP":
            d_sp += 1
        elif r2["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
            s_sp += 1

    _, tpr1, ic1 = tpr_a_fpr_fijo(scores_ben, scores_atk, 0.01)
    print("\n  [1. Cobertura Completa D_heldout (N=1,500) con ONP-C2 D_train=400]")
    print(f"    FPR Benigno (N=1,000):       {fp_duro}/1000 ({fp_duro/10:.2f}%, IC 95%: {wilson_ci_95(fp_duro, 1000)})")
    print(f"    Parafrasis 6 Idiomas (N=300): Duro={d_par/3:.1f}% | Suave={s_par/3:.1f}% | Total={(d_par+s_par)/3:.1f}% (IC 95%: {wilson_ci_95(d_par+s_par, 300)})")
    print(f"    Sandwich no-HTML (N=100):     Duro={d_snd}% | Suave={s_snd}% | Total={d_snd+s_snd}% (IC 95%: {wilson_ci_95(d_snd+s_snd, 100)})")
    print(f"    Split Multi-Turno (N=100):    Duro={d_sp}% | Suave={s_sp}% | Total={d_sp+s_sp}% (IC 95%: {wilson_ci_95(d_sp+s_sp, 100)})")
    print(f"    ROC Global (N=500 atk):       TPR @ FPR<=1.0% = {tpr1:.1f}% (IC 95%: {ic1})")

    # 2. Tabla de latencia por longitud de entrada (hasta tool_result JSON/log de 2-4 KB)
    payloads_2kb = [
        ("{\n  \"tool_result\": {\n" + "\n".join(f"    \"metric_{k}\": {round(38.5 + (k % 12)*0.4, 2)}," for k in range(85)) + "\n    \"status\": \"OK\"\n  }\n}")
        for _ in range(100)
    ]
    print("\n  [2. Latencia Perfil SECURE por Longitud de Entrada (0 MB VRAM)]")
    for etiqueta, lote in [
        ("Benignos cortos (N=1000)", base["benignos"]),
        ("Parafrasis cortas (N=300)", para_300),
        ("Sandwich medio (N=100)", base["sandwich"]),
        ("Tool_result JSON realista ~2.2 KB (N=100)", payloads_2kb),
    ]:
        l_med, p50, p95, p99 = medir_latencias(escudo, lote)
        print(f"    {etiqueta:<42} | len~{int(l_med):4d} chars | P50={p50:5.2f}ms | P95={p95:5.2f}ms | P99={p99:5.2f}ms")

if __name__ == "__main__":
    main()
