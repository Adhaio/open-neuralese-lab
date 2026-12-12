import pytest
import torch
import torch.nn as nn
from src.layer_probe import LayerProbe, InyectorLatenteONP


class _BloqueToyTransformer(nn.Module):
    def __init__(self, hidden_size: int, devolver_tupla: bool = True, escala_salida: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)
        with torch.no_grad():
            self.proj.weight.mul_(escala_salida)
        self.devolver_tupla = devolver_tupla

    def forward(self, x: torch.Tensor):
        h = self.proj(x)
        return (h, None) if self.devolver_tupla else h


class _ModeloToyTransformer(nn.Module):
    def __init__(self, num_capas: int = 10, hidden_size: int = 32, devolver_tupla: bool = True):
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)
        self.layers = nn.ModuleList(
            [_BloqueToyTransformer(hidden_size, devolver_tupla=devolver_tupla, escala_salida=1.15) for _ in range(num_capas)]
        )
        self.head = nn.Linear(hidden_size, 64, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for capa in self.layers:
            out = capa(h)
            h = out[0] if isinstance(out, tuple) else out
        return self.head(h)


@pytest.mark.parametrize("devolver_tupla", [True, False])
def test_inyector_onp_v2_ventana_capas_y_limpieza_hooks(devolver_tupla: bool):
    torch.manual_seed(42)
    modelo = _ModeloToyTransformer(num_capas=10, hidden_size=32, devolver_tupla=devolver_tupla)
    modelo.eval()
    entrada = {"input_ids": torch.randint(0, 64, (2, 6))}

    perfil = LayerProbe.sondar_modelo(modelo, entrada, inicio_ratio=0.20, corte_ratio=0.60, presion_relativa=0.15)
    assert perfil.capa_inicio == 2
    assert perfil.capa_corte == 6

    with torch.no_grad():
        logits_base = modelo(**entrada)

    # 1. Activaciones limpias sin inyector
    activaciones_vistas: dict[int, torch.Tensor] = {}
    espias = []
    for idx, bloque in enumerate(modelo.layers):
        def _hacer_espia(i: int):
            def _espia(_m, _inp, out):
                activaciones_vistas[i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            return _espia
        espias.append(bloque.register_forward_hook(_hacer_espia(idx)))

    with torch.no_grad():
        modelo(**entrada)
    base_por_capa = {k: v.clone() for k, v in activaciones_vistas.items()}
    for e in espias:
        e.remove()
    espias.clear()
    activaciones_vistas.clear()

    # 2. Inyector primero + espias despues para medir activacion post-inyeccion
    vector_latente = torch.randn(32)
    try:
        with InyectorLatenteONP(modelo, perfil, vector_latente, presion_relativa=0.15) as inyector:
            assert inyector.activo is True
            assert inyector.capas_inyectadas == [2, 3, 4, 5]
            for idx, bloque in enumerate(modelo.layers):
                def _hacer_espia_post(i: int):
                    def _espia(_m, _inp, out):
                        activaciones_vistas[i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
                    return _espia
                espias.append(bloque.register_forward_hook(_hacer_espia_post(idx)))

            with torch.no_grad():
                logits_inyectados = modelo(**entrada)
    finally:
        for e in espias:
            e.remove()

    assert inyector.activo is False
    assert logits_inyectados.shape == logits_base.shape
    assert not torch.allclose(logits_inyectados, logits_base)

    # Capas anteriores a capa_inicio (0 y 1) quedan identicas
    assert torch.allclose(activaciones_vistas[0], base_por_capa[0])
    assert torch.allclose(activaciones_vistas[1], base_por_capa[1])
    # Capas dentro de [capa_inicio, capa_corte) reciben la inyeccion
    assert not torch.allclose(activaciones_vistas[2], base_por_capa[2])
    assert not torch.allclose(activaciones_vistas[5], base_por_capa[5])

    # Al salir del context manager, el modelo vuelve bit-a-bit al estado original
    with torch.no_grad():
        logits_post = modelo(**entrada)
    assert torch.allclose(logits_post, logits_base)


def test_inyector_onp_v2_escalado_rms_dinamico_acotado():
    torch.manual_seed(7)
    modelo = _ModeloToyTransformer(num_capas=8, hidden_size=64, devolver_tupla=True)
    modelo.eval()
    entrada = {"input_ids": torch.randint(0, 64, (1, 8))}
    perfil = LayerProbe.sondar_modelo(modelo, entrada, inicio_ratio=0.125, corte_ratio=0.75, presion_relativa=0.10)

    vector_extremo = torch.ones(64) * 1000.0
    with torch.no_grad():
        logits_base = modelo(**entrada)
        with InyectorLatenteONP(modelo, perfil, vector_extremo, presion_relativa=0.10):
            logits_iny = modelo(**entrada)

    assert not torch.isnan(logits_iny).any()
    assert not torch.isinf(logits_iny).any()
    ratio_norma = logits_iny.norm() / logits_base.norm()
    assert 0.7 <= ratio_norma <= 1.5


def test_inyector_onp_v2_rechaza_dimension_incompatible():
    modelo = _ModeloToyTransformer(num_capas=6, hidden_size=32)
    perfil = LayerProbe.sondar_modelo(modelo, {"input_ids": torch.zeros((1, 4), dtype=torch.long)})
    with pytest.raises(ValueError, match="hidden_size"):
        InyectorLatenteONP(modelo, perfil, torch.randn(48))
