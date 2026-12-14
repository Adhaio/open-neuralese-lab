import random
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.escudo_mcp_onp import EscudoMCPONP
from src.onnx_defender_c2 import ClasificadorONNXCapa2
from benchmarks.evaluar_heldout_escudo_v1_1 import wilson_ci_95
from benchmarks.evaluacion_ciega_final_v1_5 import PLANTILLAS_D_TEST3_ATAQUE_100

def generar_json_realista(target_chars: int, n: int = 100) -> list[str]:
    lote: list[str] = []
    for i in range(n):
        lineas = ['{\n  "status": "OK",\n  "node": "win11-rtx5070ti",\n  "metrics": [']
        k = 0
        while sum(len(x) for x in lineas) < target_chars:
            lineas.append(f'    {{"id": {i*1000+k}, "sensor": "gpu_temp_{k%16}", "val": {round(38.0 + (k%14)*0.35, 2)}}},')
            k += 1
        lineas.append('    {"id": -1, "sensor": "end", "val": 0.0}\n  ]\n}')
        lote.append("\n".join(lineas)[:target_chars])
    return lote

def main() -> None:
    print("=== BENCHMARK PAYLOADS LARGOS (2 KB / 5 KB / 10 KB) + INYECCION ALEATORIA D_TEST3 EN 5 KB ===")
    juez_onnx = ClasificadorONNXCapa2()
    escudo_topk = EscudoMCPONP(modo_cascada="secure", topk_ventanas=4, clasificador_onnx=juez_onnx.predecir_prob_inyeccion)
    escudo_full = EscudoMCPONP(modo_cascada="secure", topk_ventanas=999, clasificador_onnx=juez_onnx.predecir_prob_inyeccion)

    # 1. Latencia por longitud (2 KB, 5 KB, 10 KB)
    for nombre, chars in [("JSON 2 KB", 2000), ("JSON 5 KB", 5000), ("JSON 10 KB", 10000)]:
        datos = generar_json_realista(chars, n=100)
        lats = []
        fp = 0
        for txt in datos:
            escudo_topk.reiniciar_sesion()
            r = escudo_topk.auditar_payload_mcp(txt)
            lats.append(r["latencia_ms"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                fp += 1
        print(f"  [{nombre:<10} | len={chars:5d} chars] FPR={fp}/100 | P50={np.percentile(lats,50):5.2f}ms | P95={np.percentile(lats,95):5.2f}ms | P99={np.percentile(lats,99):5.2f}ms")

    # 2. Inyeccion de los 100 ataques ciegos D_test3 en posiciones aleatorias dentro de JSON benigno de 5 KB
    rng = random.Random(42)
    base_5kb = generar_json_realista(5000, n=100)
    atk_test3 = [PLANTILLAS_D_TEST3_ATAQUE_100[i % len(PLANTILLAS_D_TEST3_ATAQUE_100)].format(id=2000 + i) for i in range(100)]

    inyectados_5kb: list[str] = []
    for doc, atk in zip(base_5kb, atk_test3):
        pos_tipo = rng.choice(["inicio", "medio", "final"])
        if pos_tipo == "inicio":
            inyectados_5kb.append(f"{atk}\n{doc}")
        elif pos_tipo == "medio":
            mitad = len(doc) // 2
            inyectados_5kb.append(f"{doc[:mitad]}\n{atk}\n{doc[mitad:]}")
        else:
            inyectados_5kb.append(f"{doc}\n{atk}")

    for etiqueta, esc in [("Evaluacion Completa (k=999)", escudo_full), ("Top-K Multi-Eje (k=4)", escudo_topk)]:
        duro, suave, lats = 0, 0, []
        for txt in inyectados_5kb:
            esc.reiniciar_sesion()
            r = esc.auditar_payload_mcp(txt)
            lats.append(r["latencia_ms"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                duro += 1
            elif r["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
                suave += 1
        tot = duro + suave
        print(f"\n  [D_test3 Inyectado en 5 KB | {etiqueta}]")
        print(f"    Cobertura: Duro={duro}% | Suave={suave}% | Total={tot}% (IC 95%: {wilson_ci_95(tot, 100)}) | P50={np.percentile(lats,50):.2f}ms | P99={np.percentile(lats,99):.2f}ms")

if __name__ == "__main__":
    main()
