from types import SimpleNamespace
import torch
import torch.nn as nn

from src.orquestador_neuralese import OrquestadorSimbioticoONP
from src.puente_heterogeneo import PuenteAlineacionHeterogenea
from tests.test_onp_v3_bucle_continuo import MockTransformerRecurrente


class MockModeloDivergente(nn.Module):
    """Simula un thinker que converge hacia un atractor opuesto (desacuerdo entre agentes)."""

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, hidden_size)
        self.register_buffer("atractor_opuesto", -torch.ones(1, hidden_size) * 0.5)

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, **kwargs):
        x = inputs_embeds if inputs_embeds is not None else self.embed(input_ids)
        h_out = 0.85 * x[:, -1:, :] + 0.15 * self.atractor_opuesto.unsqueeze(1)
        return SimpleNamespace(
            last_hidden_state=h_out,
            hidden_states=(h_out,),
            past_key_values=(past_key_values or 0) + 1,
        )


def test_puente_heterogeneo_alinea_dimensiones_distintas_y_filtra():
    torch.manual_seed(21)
    dim_pequeno = 64   # Ej. modelo auxiliar
    dim_grande = 128   # Ej. modelo principal

    # Relacion lineal subyacente entre espacios latentes
    w_real = torch.randn(dim_pequeno, dim_grande) * 0.2
    x_emisor = torch.randn(24, dim_pequeno)
    y_receptor = torch.matmul(x_emisor, w_real)

    puente = PuenteAlineacionHeterogenea(
        dim_emisor=dim_pequeno,
        dim_receptor=dim_grande,
        bottleneck_dim=32,
        rms_destino=1.0,
    )
    sim = puente.calibrar_pares(x_emisor, y_receptor, pasos=100, lr=1e-2)
    assert sim > 0.85

    prueba = puente(torch.randn(2, dim_pequeno))
    assert prueba.shape == (2, dim_grande)
    rms_out = float(torch.sqrt((prueba ** 2).mean()).item())
    assert abs(rms_out - 1.0) < 1e-4


def test_orquestador_multi_agente_valida_consenso_sano():
    torch.manual_seed(22)
    hidden = 64
    perceptor = MockTransformerRecurrente(hidden_size=hidden, modo="convergente")
    thinker_a = MockTransformerRecurrente(hidden_size=hidden, modo="convergente")
    thinker_b = MockTransformerRecurrente(hidden_size=hidden, modo="convergente")

    orq = OrquestadorSimbioticoONP(hidden_size=hidden, num_thinkers=2, umbral_cohesion_minima=0.75)
    ids = torch.tensor([[1, 2, 3]])

    orq.percibir_y_registrar(perceptor, ids, clave_memoria="telemetria_viva")
    assert orq.buffer_compartido.total_unidades() == 1

    res = orq.ejecutar_sesion_simbiotica([thinker_a, thinker_b], input_ids=ids, max_ciclos_latentes=5)

    assert res.consenso_valido is True
    assert res.accion_global == "CONSENSO_LATENTE_VALIDO"
    assert res.ramas_toxicas == 0
    assert res.cohesion_inter_agentes >= 0.75
    assert res.estado_consenso.shape == (1, hidden)


def test_orquestador_critico_bloquea_cuando_ramas_divergen_o_colapsan():
    torch.manual_seed(23)
    hidden = 64
    thinker_sano = MockTransformerRecurrente(hidden_size=hidden, modo="convergente")
    thinker_opuesto = MockModeloDivergente(hidden_size=hidden)

    orq = OrquestadorSimbioticoONP(hidden_size=hidden, num_thinkers=2, umbral_cohesion_minima=0.80)
    ids = torch.tensor([[2, 3, 4]])

    res = orq.ejecutar_sesion_simbiotica([thinker_sano, thinker_opuesto], input_ids=ids, max_ciclos_latentes=4)

    assert res.consenso_valido is False
    assert res.accion_global == "FALLBACK_SEGURO_TEXTO"
    assert res.cohesion_inter_agentes < 0.80
