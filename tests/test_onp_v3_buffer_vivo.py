import pytest
import torch

from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.layer_probe import PerfilCapasONP


def test_filtro_ortogonal_suprime_outliers_masivos():
    torch.manual_seed(42)
    hidden = 64
    filtro = FiltroOrtogonalOutliers(hidden_size=hidden, num_componentes_outlier=4, rms_objetivo=1.25)

    # Simulamos activaciones normales + un outlier masivo persistente en el eje 0 (estilo L6 Qwen3-14B)
    base = torch.randn(32, hidden) * 0.5
    base[:, 0] += 55.0
    filtro.calibrar_desde_activaciones(base)

    vector_contaminado = torch.randn(hidden) * 0.5
    vector_contaminado[0] = 60.0

    limpio = filtro(vector_contaminado)
    rms_final = float(torch.sqrt((limpio ** 2).mean()).item())

    assert abs(rms_final - 1.25) < 1e-4
    # El eje 0 ya no domina la energia del vector
    assert abs(float(limpio[0].item())) < 5.0


def test_diagnostico_atractor_detecta_estabilidad_y_colapso():
    filtro = FiltroOrtogonalOutliers(hidden_size=32, rms_objetivo=1.0)

    h0 = torch.randn(1, 32)
    h0 = h0 / torch.sqrt((h0 ** 2).mean())

    # 1. Trayectoria sana convergente (pequeno refinamiento direccionado)
    h1 = h0 + 0.15 * torch.randn(1, 32)
    h1 = h1 / torch.sqrt((h1 ** 2).mean())
    diag_sano = filtro.evaluar_estabilidad_atractor(h0, h1, rms_referencia=1.0)
    assert diag_sano.estable is True
    assert diag_sano.toxico is False

    # 2. Atractor degenerado (bucle identico congelado)
    diag_bucle = filtro.evaluar_estabilidad_atractor(h0, h0.clone(), rms_referencia=1.0)
    assert diag_bucle.toxico is True
    assert diag_bucle.estable is False

    # 3. Explosion de norma (outlier desbocado)
    h_explosivo = h0 * 25.0
    diag_explosion = filtro.evaluar_estabilidad_atractor(h0, h_explosivo, rms_referencia=1.0)
    assert diag_explosion.toxico is True
    assert diag_explosion.estable is False


def test_buffer_estado_vivo_negocia_impulso_dinamico_y_diferenciable():
    torch.manual_seed(7)
    hidden = 128
    buffer = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=32, presion_maxima=0.20)

    # Registramos dos unidades semanticas distintas
    v_telemetria = torch.zeros(hidden)
    v_telemetria[:16] = 2.0
    v_vision = torch.zeros(hidden)
    v_vision[16:32] = 2.0

    buffer.registrar_unidad("telemetria", v_telemetria, {"dominio": "sistema"})
    buffer.registrar_unidad("vision", v_vision, {"dominio": "ui"})
    assert buffer.total_unidades() == 2

    perfil = PerfilCapasONP(
        arquitectura="MockQwen (model.layers)",
        total_capas=40,
        hidden_size=hidden,
        capa_inicio=5,
        capa_corte=28,
        inicio_ratio=0.12,
        corte_ratio=0.70,
        rms_por_capa={5: 1.25},
        escala_inyeccion_recomendada=0.1875,
    )

    estado_sesion = torch.randn(2, hidden, requires_grad=True)
    delta, relevancia = buffer.negociar_impulso(estado_sesion, perfil_capas=perfil, idx_capa=5)

    assert delta.shape == (2, hidden)
    assert set(relevancia.keys()) == {"telemetria", "vision"}
    assert abs(sum(relevancia.values()) - 1.0) < 1e-4

    # Verificar que es diferenciable end-to-end para entrenamiento ligero sin tocar pesos base
    perdida = (delta ** 2).mean()
    perdida.backward()
    assert estado_sesion.grad is not None
    assert buffer.operador.proj_salida.weight.grad is not None


def test_buffer_vacio_retorna_impulso_cero():
    buffer = BufferEstadoVivo(hidden_size=64)
    h = torch.randn(64)
    delta, rel = buffer.negociar_impulso(h)
    assert torch.allclose(delta, torch.zeros_like(h))
    assert rel == {}


def test_buffer_vivo_momentum_y_blindaje_ood():
    torch.manual_seed(99)
    hidden = 64
    buffer = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=16)

    ancla_a = torch.zeros(hidden)
    ancla_a[:8] = 3.0
    ancla_b = torch.zeros(hidden)
    ancla_b[8:16] = 3.0

    buffer.registrar_unidad("dominio_a", ancla_a)
    buffer.registrar_unidad("dominio_b", ancla_b)

    # 1. Actualizacion con momentum suave
    desplazado = ancla_a.clone()
    desplazado[:8] = 4.0
    buffer.actualizar_con_momentum("dominio_a", desplazado, momentum=0.8)
    esperado = 0.8 * 3.0 + 0.2 * 4.0
    assert abs(float(buffer._unidades["dominio_a"].vector_semilla[0].item()) - esperado) < 1e-4

    # 2. Consulta dentro de cuenca -> luz verde
    consulta_valida = ancla_a + torch.randn(hidden) * 0.1
    delta_ok, _, diag_ok = buffer.negociar_con_auditoria_ood(
        estado_sesion=consulta_valida,
        vector_consulta_semantica=consulta_valida,
        umbral_similitud_min=0.40,
        umbral_entropia_max=0.98,
    )
    assert diag_ok.dentro_de_cuenca is True
    assert float(delta_ok.abs().sum().item()) > 0.0

    # 3. Consulta ortogonal / ruido puro -> bloqueo OOD
    ruido_ood = torch.zeros(hidden)
    ruido_ood[32:] = 5.0
    delta_ood, rel_ood, diag_ood = buffer.negociar_con_auditoria_ood(
        estado_sesion=ruido_ood,
        vector_consulta_semantica=ruido_ood,
        umbral_similitud_min=0.40,
    )
    assert diag_ood.dentro_de_cuenca is False
    assert rel_ood == {}
    assert torch.allclose(delta_ood, torch.zeros_like(ruido_ood))
