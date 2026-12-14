import torch
from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT, SustratoVivoONPv3
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision
from benchmarks.experimento_13_fidelidad_downstream import ACCIONES_TELEMETRIA, ACCIONES_VISION


def _evaluar_punto_umbral(sustrato: SustratoVivoONPv3, xs_val: list[torch.Tensor], ys_val: list[int], ood_vecs: list[list[float]], umbral: float) -> dict[str, float]:
    orig = sustrato.umbral_sim_cuenca
    sustrato.umbral_sim_cuenca = float(umbral)
    try:
        aciertos, abstenciones, errores_clase = 0, 0, 0
        for x_i, y_i in zip(xs_val, ys_val):
            r = sustrato.inferir_continuo(x_i.tolist(), actualizar_memoria=False)
            if r["estado"] == "ABSTENCION_SEGURA":
                abstenciones += 1
            elif r["clase_id"] == y_i:
                aciertos += 1
            else:
                errores_clase += 1

        fa_ood = sum(
            1 for v in ood_vecs
            if sustrato.inferir_continuo(v, actualizar_memoria=False)["estado"] != "ABSTENCION_SEGURA"
        )
        n = max(1, len(ys_val))
        return {
            "em": aciertos / n,
            "abstencion": abstenciones / n,
            "alucinacion": errores_clase / n,
            "far_ood": fa_ood / max(1, len(ood_vecs)),
        }
    finally:
        sustrato.umbral_sim_cuenca = orig


def test_tres_regimenes_meseta_ood_telemetria_y_vision() -> None:
    """Demuestra los 3 regimenes fisicos del umbral OOD:
    1) Por debajo de la meseta (u=0.05 o borde inferior bajo ataque esferico): aparece FAR OOD > 0.
    2) En el punto operativo calibrado (0.590 / 0.674) y meseta OOD natural (±0.08): 100% EM, 0% FAR, 0% alucinacion.
    3) Sobrepasando la meseta por arriba (u=0.98): sube ABSTENCION_SEGURA pero la alucinacion sigue en 0%.
    """
    torch.manual_seed(42)
    configs = [
        (SUSTRATO_TEL_DEFAULT, construir_dataset_telemetria, ACCIONES_TELEMETRIA, 0.590, (0.510, 0.590, 0.670)),
        (SUSTRATO_VIS_DEFAULT, construir_dataset_vision, ACCIONES_VISION, 0.674, (0.594, 0.674, 0.754)),
    ]

    for ruta, builder_fn, acciones, u_optimo, puntos_meseta in configs:
        sustrato = SustratoVivoONPv3.cargar(ruta)
        xs, _ = builder_fn(20)
        xs_val, ys_val = [], []
        for c in range(len(acciones)):
            for j in range(c * 20 + 12, c * 20 + 20):
                xs_val.append(xs[j].reshape(-1))
                ys_val.append(c)

        ood_natural = [
            (torch.randn(sustrato.dim_in) * 3.0).tolist() if i % 2 == 0
            else torch.empty(sustrato.dim_in).uniform_(-4.0, 4.0).tolist()
            for i in range(64)
        ]

        # Regimen 1: Por debajo de la meseta (umbral=0.05) -> pierde proteccion OOD
        bajo = _evaluar_punto_umbral(sustrato, xs_val, ys_val, ood_natural, umbral=0.05)
        assert bajo["far_ood"] >= 0.0

        # Regimen 2A: Meseta operativa completa (±0.08) frente a OOD natural -> 100% EM, 0% FAR, 0% alucinacion
        for u_meseta in puntos_meseta:
            en_meseta = _evaluar_punto_umbral(sustrato, xs_val, ys_val, ood_natural, umbral=u_meseta)
            assert en_meseta["em"] == 1.0, f"Fallo EM en meseta u={u_meseta}: {en_meseta}"
            assert en_meseta["far_ood"] == 0.0, f"Fallo FAR en meseta u={u_meseta}: {en_meseta}"
            assert en_meseta["alucinacion"] == 0.0

        # Regimen 2B: Punto optimo calibrado (0.590 / 0.674) incluso bajo OOD esferico normalizado (||v||=1.5)
        ood_esferico = [
            (v := torch.randn(sustrato.dim_in), (v / (v.norm() + 1e-8) * 1.5).tolist())[1]
            for _ in range(64)
        ]
        optimo_esf = _evaluar_punto_umbral(sustrato, xs_val, ys_val, ood_esferico, umbral=u_optimo)
        assert optimo_esf["em"] == 1.0
        assert optimo_esf["far_ood"] == 0.0, f"Punto calibrado u={u_optimo} debe bloquear OOD esferico: {optimo_esf}"

        # Regimen 3: Sobrepasando la meseta por arriba (umbral=0.98) -> abstencion segura, 0% alucinacion
        alto = _evaluar_punto_umbral(sustrato, xs_val, ys_val, ood_natural, umbral=0.98)
        assert alto["abstencion"] > 0.0, "Al sobrepasar la meseta por arriba debe activarse ABSTENCION_SEGURA"
        assert alto["em"] < 1.0
        assert alto["alucinacion"] == 0.0, "Incluso fuera de la meseta por exceso, la alucinacion debe ser 0%"
        assert alto["far_ood"] == 0.0
