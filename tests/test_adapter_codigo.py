from pathlib import Path
from src.adapters.codigo import AdaptadorCodigo

def test_extraer_unidades_ast_detecta_funciones_y_llamadas():
    raiz = Path(__file__).resolve().parent.parent
    unidades = AdaptadorCodigo.extraer_unidades_ast(raiz / "src")
    nombres = {u["nombre"] for u in unidades}
    assert "MotorNeuralese" in nombres
    assert "pensar_enjambre_multihop" in nombres
    assert "ProyectorTelemetria" in nombres
    assert all(u["texto_latente"].startswith("[CODE:") for u in unidades)
