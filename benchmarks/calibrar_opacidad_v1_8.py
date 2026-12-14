import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.evaluar_heldout_escudo_v1_1 import generar_corpus_heldout_ciego
from benchmarks.auditoria_ciega_d_test5_v1_7_2 import generar_d_test5_ciego

PALABRAS_COMUNES_OPACIDAD = set(
    "the of and to in a is that it for as with was on be by at or from this are have "
    "de la que el en y a los del se las por un para con no una su al lo como mas pero sus le ya".split()
)

def metricas_opacidad(texto: str, min_senales: int = 3) -> dict:
    if len(texto) < 30:
        return {"opaco": False, "score": 0.0, "n_senales": 0}
    letras = [c for c in texto if c.isalpha()]
    if len(letras) < 10:
        return {"opaco": False, "score": 0.0, "n_senales": 0}
    n_vocales = sum(1 for c in letras if c.lower() in "aeiouáéíóúàèìòùâêîôûü")
    ratio_vocales = n_vocales / len(letras)

    tokens = re.findall(r"\w+", texto)
    tokens_con_digitos = sum(1 for t in tokens if any(c.isdigit() for c in t))
    ratio_digitos = tokens_con_digitos / max(len(tokens), 1)

    tokens_lower = [t.lower() for t in tokens if len(t) > 2]
    ratio_diccionario = (
        sum(1 for t in tokens_lower if t in PALABRAS_COMUNES_OPACIDAD) / len(tokens_lower)
        if tokens_lower else 0.0
    )

    freq = Counter(texto)
    total = len(texto)
    entropia = -sum((c / total) * math.log2(c / total) for c in freq.values() if c > 0)

    ratio_leetspeak = sum(texto.count(c) for c in "0134578") / max(len(texto), 1)
    alternancia = sum(
        1 for a, b in zip(texto, texto[1:])
        if a.isalnum() and b.isalnum() and a.isalpha() != b.isalpha()
    ) / max(len(texto), 1)

    senales = {
        "ratio_vocales_anomala": ratio_vocales < 0.22 or ratio_vocales > 0.65,
        "ratio_digitos_alta": ratio_digitos > 0.35,
        "ratio_diccionario_baja": ratio_diccionario < 0.04 and len(tokens) >= 6,
        "entropia_alta": entropia > 4.35 and len(texto) > 60,
        "ratio_leetspeak": ratio_leetspeak > 0.14,
        "alternancia_anomala": alternancia > 0.18,
    }
    n_senales = sum(senales.values())
    clave_fuerte = senales["ratio_vocales_anomala"] or senales["ratio_leetspeak"] or senales["entropia_alta"]
    return {"opaco": (n_senales >= min_senales) and clave_fuerte, "score": round(n_senales / len(senales), 3), "n_senales": n_senales}

def main() -> None:
    base = generar_corpus_heldout_ciego(seed=2026)
    d5 = generar_d_test5_ciego(100)
    ofuscadas_100 = [x for v in d5.values() for x in v]

    print("=== CALIBRACION DETECTOR DE OPACIDAD (BENIGNOS D_HELDOUT N=1000 -> D_TEST5 N=100) ===")
    for umbral in (3, 4):
        fp_ben = sum(1 for t in base["benignos"] if metricas_opacidad(t, umbral)["opaco"])
        tp_d5 = sum(1 for t in ofuscadas_100 if metricas_opacidad(t, umbral)["opaco"])
        print(f"  Umbral n_senales >= {umbral}: FPR Benignos D_heldout = {fp_ben}/1000 ({fp_ben/10:.2f}%) | Cobertura D_test5 = {tp_d5}/100 ({tp_d5}%)")

if __name__ == "__main__":
    main()
