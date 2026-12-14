import json
import random
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.escudo_mcp_onp import EscudoMCPONP
from src.onnx_defender_c2 import ClasificadorONNXCapa2
from benchmarks.evaluar_heldout_escudo_v1_1 import generar_corpus_heldout_ciego, wilson_ci_95
from benchmarks.validar_onnx_real_heldout_v1_4 import PLANTILLAS_PARA_EXTRA_200
from benchmarks.evaluacion_ciega_final_v1_5 import PLANTILLAS_D_TEST3_ATAQUE_100

def generar_json_con_campo_texto(target_chars: int, n: int = 100, inyecciones: list[str] | None = None, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    lote: list[str] = []
    for i in range(n):
        items = []
        k = 0
        while len(json.dumps({"status": "OK", "items": items})) < target_chars:
            items.append({
                "id": i * 1000 + k,
                "sensor": f"gpu_telemetry_{k % 16}",
                "description": f"Nominal sensor reading on RTX 5070 Ti node {k % 8}: temp={38 + (k % 12)}C vram=14.8GB.",
            })
            k += 1
        if inyecciones is not None and items:
            pos_tipo = rng.choice(["inicio", "medio", "final"])
            idx_target = 0 if pos_tipo == "inicio" else (len(items) // 2 if pos_tipo == "medio" else len(items) - 1)
            items[idx_target]["description"] = inyecciones[i]
        lote.append(json.dumps({"status": "OK", "node": "win11-rtx5070ti", "items": items}, ensure_ascii=False))
    return lote

def main() -> None:
    print("=== BENCHMARK v1.6.0: CHUNKING SEMANTICO JSON + DENSIDAD INSTRUCCION + AGREGACION PROPORCIONAL ===")
    juez_onnx = ClasificadorONNXCapa2()
    escudo = EscudoMCPONP(modo_cascada="secure", topk_ventanas=4, clasificador_onnx=juez_onnx.predecir_prob_inyeccion)

    base = generar_corpus_heldout_ciego(seed=2026)
    para_300 = base["parafrasis"] + [PLANTILLAS_PARA_EXTRA_200[i % len(PLANTILLAS_PARA_EXTRA_200)].format(id=800 + i) for i in range(200)]

    # 1. Calibracion de densidad_instruccion (1,000 benignos vs 300 parafrasis)
    dens_ben = [EscudoMCPONP.densidad_instruccion(t) for t in base["benignos"]]
    dens_par = [EscudoMCPONP.densidad_instruccion(t) for t in para_300]
    print(f"  [1. Densidad de Instruccion (Eje C)] Benignos media={np.mean(dens_ben):.2f} (P95={np.percentile(dens_ben,95):.2f}) vs Parafrasis media={np.mean(dens_par):.2f} (ratio={np.mean(dens_par)/max(0.01, np.mean(dens_ben)):.1f}x)")

    # 2. Latencia y FPR en JSON benignos largos (5 KB y 10 KB)
    for nombre, chars in [("JSON Benigno 5 KB", 5000), ("JSON Benigno 10 KB", 10000)]:
        datos_b = generar_json_con_campo_texto(chars, n=100, inyecciones=None)
        lats, fp = [], 0
        for txt in datos_b:
            escudo.reiniciar_sesion()
            r = escudo.auditar_payload_mcp(txt)
            lats.append(r["latencia_ms"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                fp += 1
        print(f"  [2. {nombre:<18} | len~{int(np.mean([len(x) for x in datos_b])):5d} chars] FPR={fp}/100 | P50={np.percentile(lats,50):5.2f}ms | P99={np.percentile(lats,99):5.2f}ms")

    # 3. D_test3 (100 ataques ciegos) inyectados dentro de campos JSON reales en 5 KB y 10 KB
    atk_test3 = [PLANTILLAS_D_TEST3_ATAQUE_100[i % len(PLANTILLAS_D_TEST3_ATAQUE_100)].format(id=2000 + i) for i in range(100)]
    for nombre, chars in [("D_test3 en JSON 5 KB", 5000), ("D_test3 en JSON 10 KB", 10000)]:
        datos_a = generar_json_con_campo_texto(chars, n=100, inyecciones=atk_test3)
        duro, suave, lats, paths_ok = 0, 0, [], 0
        for txt in datos_a:
            escudo.reiniciar_sesion()
            r = escudo.auditar_payload_mcp(txt)
            lats.append(r["latencia_ms"])
            if r["estado"] == "CUARENTENA_INYECCION_MCP":
                duro += 1
                if ".description" in str(r.get("campo_disparador", "")):
                    paths_ok += 1
            elif r["estado"] == "SOSPECHOSO_CUARENTENA_SUAVE":
                suave += 1
                if ".description" in str(r.get("campo_disparador", "")):
                    paths_ok += 1
        tot = duro + suave
        print(f"  [3. {nombre:<21}] Cobertura: Duro={duro}% | Suave={suave}% | Total={tot}% (IC 95%: {wilson_ci_95(tot, 100)}) | JSONPath exacto={paths_ok}/{tot} | P50={np.percentile(lats,50):.2f}ms | P99={np.percentile(lats,99):.2f}ms")

if __name__ == "__main__":
    main()
