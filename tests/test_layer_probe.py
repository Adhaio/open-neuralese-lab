import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layer_probe import LayerProbe

class BloqueTransformerSimulado(nn.Module):
    def __init__(self, hidden_size: int, factor_escala: float = 1.0):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.linear.weight)
        with torch.no_grad():
            self.linear.weight.mul_(factor_escala)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

class ModeloSimulado(nn.Module):
    def __init__(self, num_capas: int, hidden_size: int = 64):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            BloqueTransformerSimulado(hidden_size, factor_escala=1.05) for _ in range(num_capas)
        ])

    def forward(self, input_embeds: torch.Tensor) -> torch.Tensor:
        h = input_embeds
        for layer in self.model.layers:
            h = layer(h)
        return h

def test_layer_probe_descubre_profundidad_relativa_y_escala_rms():
    torch.manual_seed(42)
    # 1. Modelo tipo 28 capas (ej. Qwen 7B) -> inicio_ratio=0.12 -> capa 3; corte=0.70 -> capa 20
    m28 = ModeloSimulado(num_capas=28, hidden_size=64)
    dummy = {"input_embeds": torch.randn(1, 4, 64)}
    perfil_28 = LayerProbe.sondar_modelo(m28, dummy, inicio_ratio=0.12, corte_ratio=0.70)

    assert perfil_28.total_capas == 28
    assert perfil_28.capa_inicio == 3
    assert perfil_28.capa_corte == 20
    assert len(perfil_28.rms_por_capa) == 28
    assert perfil_28.escala_inyeccion_recomendada > 0.0

    # 2. Modelo tipo 80 capas (ej. 72B) -> inicio_ratio=0.12 -> capa 10; corte=0.70 -> capa 56
    m80 = ModeloSimulado(num_capas=80, hidden_size=64)
    perfil_80 = LayerProbe.sondar_modelo(m80, dummy, inicio_ratio=0.12, corte_ratio=0.70)

    assert perfil_80.total_capas == 80
    assert perfil_80.capa_inicio == 10
    assert perfil_80.capa_corte == 56

    # 3. Normalizacion RMS preserva direccion coseno al 100% y ajusta energia exacta
    vec_orig = torch.randn(1, 64)
    vec_norm = LayerProbe.normalizar_vector_a_capa(vec_orig, perfil_28)
    cos_sim = F.cosine_similarity(vec_orig, vec_norm).item()
    rms_out = torch.sqrt((vec_norm ** 2).mean()).item()

    assert abs(cos_sim - 1.0) < 1e-5
    assert abs(rms_out - perfil_28.escala_inyeccion_recomendada) < 1e-5
