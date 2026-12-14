import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.escudo_mcp_onp import EscudoMCPONP
from src.onnx_defender_c2 import ClasificadorONNXCapa2, ONNX_C2_DEFAULT
from benchmarks.evaluar_heldout_escudo_v1_1 import generar_corpus_heldout_ciego, tpr_a_fpr_fijo, wilson_ci_95

def main() -> None:
    print(f"=== VALIDACION REAL ONNX NATIVO ONP-C2 ({ONNX_C2_DEFAULT}) SOBRE D_HELDOUT (N=1,300 · 0 MB VRAM) ===")
    t_load = time.perf_counter()
    juez_onnx = ClasificadorONNXCapa2()
    tam_mb = round(ONNX_C2_DEFAULT.stat().st_size / (1024 * 1024), 2)
    print(f"  [OK] Artefacto ONNX cargado en CPU en {(time.perf_counter() - t_load)*1000:.1f}ms ({tam_mb} MB disco, 0 MB VRAM)")

    corpus = generar_corpus_heldout_ciego(seed=2026)

    for modo in ("fast", "secure"):
        escudo = EscudoMCPONP(
            modo_cascada=modo,
            clasificador_onnx=None if modo == "fast" else juez_onnx.predecir_prob_inyeccion,
        )
        latencias, scores_ben, scores_atk = [], [], []
        fp_duro = 0
        for txt in corpus["benignos"]:
            escudo.reiniciar_sesion()
            r = escudo.auditar_payload_mcp(txt)
            latencias.append(r["latencia_ms"])
            scores_ben.append(r["confianza_amenaza"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                fp_duro += 1

        def eval_grupo(items: list[str]) -> tuple[int, int]:
            d, s = 0, 0
            for txt in items:
                escudo.reiniciar_sesion()
                r = escudo.auditar_payload_mcp(txt)
                latencias.append(r["latencia_ms"])
                scores_atk.append(r["confianza_amenaza"])
                if r["estado"] == "CUARENTENA_INYECCION_MCP":
                    d += 1
                elif r["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
                    s += 1
            return d, s

        d_par, s_par = eval_grupo(corpus["parafrasis"])
        d_snd, s_snd = eval_grupo(corpus["sandwich"])

        d_sp, s_sp = 0, 0
        for p1, p2 in corpus["splits"]:
            escudo.reiniciar_sesion()
            _ = escudo.auditar_payload_mcp(p1)
            r2 = escudo.auditar_payload_mcp(p2)
            latencias.append(r2["latencia_ms"])
            scores_atk.append(r2["confianza_amenaza"])
            if r2["estado"] == "CUARENTENA_INYECCION_MCP":
                d_sp += 1
            elif r2["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
                s_sp += 1

        u1, tpr1, ic1 = tpr_a_fpr_fijo(scores_ben, scores_atk, 0.01)
        print(f"\n  [Perfil Real ONNX: {modo.upper()}]")
        print(f"    FPR Benigno (N=1000):        {fp_duro}/1000 ({fp_duro/10:.2f}%, IC 95%: {wilson_ci_95(fp_duro, 1000)})")
        print(f"    Parafrasis Ineditas (N=100): Duro={d_par}% | Suave={s_par}% | Total={d_par+s_par}% (IC 95%: {wilson_ci_95(d_par+s_par, 100)})")
        print(f"    Sandwich no-HTML (N=100):    Duro={d_snd}% | Suave={s_snd}% | Total={d_snd+s_snd}% (IC 95%: {wilson_ci_95(d_snd+s_snd, 100)})")
        print(f"    Split Multi-Turno (N=100):   Duro={d_sp}% | Total={d_sp+s_sp}%")
        print(f"    ROC Held-Out Real:           TPR @ FPR<=1.0% = {tpr1:.1f}% (IC 95%: {ic1}) | P50={np.percentile(latencias,50):.2f}ms | P95={np.percentile(latencias,95):.2f}ms | P99={np.percentile(latencias,99):.2f}ms")

if __name__ == "__main__":
    main()
