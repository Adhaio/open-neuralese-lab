import torch
from src.adapters.telemetria import ProyectorTelemetria

def test_proyector_telemetria_forma_y_determinismo():
    torch.manual_seed(42)
    proj = ProyectorTelemetria(num_canales=4, ventana=16, dim_huginn=5280).eval()
    señal = torch.randn(2, 16, 4)
    with torch.no_grad():
        salida = proj(señal)
    assert salida.shape == (2, 5280)
    assert not torch.isnan(salida).any()
