from unittest.mock import MagicMock
import torch
import torch.nn.functional as F
from src.agente_autonomo import AgenteNeuralese, INTENCIONES_BASE

def test_agente_decide_accion_sin_tokens_y_vigila_carpeta(tmp_path):
    motor = MagicMock(); motor.device = "cpu"
    n = len(INTENCIONES_BASE)
    base = F.normalize(torch.eye(n, 10560), dim=-1)
    motor.pensar_lote_latente.return_value = base
    motor.pensar_latente.return_value = {"vector": base[2]}

    agente = AgenteNeuralese(motor, carpeta_vigilada=tmp_path)
    dec = agente.decidir_accion("Where is the bug in auth?")
    assert dec["accion"] == "CONSULTAR_CODIGO"
    assert dec["tokens_decision"] == 0

    archivo = tmp_path / "nuevo.py"
    archivo.write_text("def hola(): pass", encoding="utf-8")
    assert len(agente.detectar_cambios_carpeta()) == 1
    assert agente.detectar_cambios_carpeta() == []
