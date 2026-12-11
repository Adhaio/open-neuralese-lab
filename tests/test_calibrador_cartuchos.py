from unittest.mock import MagicMock
import torch
import torch.nn.functional as F
from src.adapters.telemetria import ProyectorTelemetria
from src.calibrador_cartuchos import CalibradorCartuchos

def test_calibrador_alinea_y_exporta_cartucho(tmp_path):
    torch.manual_seed(42); motor = MagicMock()
    motor.device = "cpu"
    objetivos_mock = F.normalize(torch.randn(4, 10560), dim=-1)
    motor.pensar_lote_latente.return_value = objetivos_mock

    proj = ProyectorTelemetria(num_canales=4, ventana=16, dim_huginn=5280)
    cal = CalibradorCartuchos(motor, proj)
    sensores = torch.randn(4, 16, 4)

    res = cal.entrenar_cartucho(sensores, ["normal", "sobrecalentamiento", "caida voltaje", "saturacion red"], epochs=120)
    assert res["alineacion_coseno"] > 0.70

    archivo = tmp_path / "cartucho_telemetria.pt"
    cal.exportar_cartucho(archivo, modalidad="telemetria")
    assert archivo.exists()

    proj2 = ProyectorTelemetria(num_canales=4, ventana=16, dim_huginn=5280)
    cal2 = CalibradorCartuchos(motor, proj2)
    meta = cal2.cargar_cartucho(archivo)
    assert meta["modalidad"] == "telemetria"
