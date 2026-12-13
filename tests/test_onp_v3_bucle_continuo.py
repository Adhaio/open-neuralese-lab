from types import SimpleNamespace
import torch
import torch.nn as nn

from src.bucle_continuo import BuclePensamientoContinuo
from src.buffer_vivo import BufferEstadoVivo


class MockTransformerRecurrente(nn.Module):
    """Simula un LLM que evoluciona estados ocultos hacia un atractor estable o caotico."""

    def __init__(self, hidden_size: int = 64, modo: str = "convergente") -> None:
        super().__init__()
        self.embed = nn.Embedding(32, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.modo = modo
        with torch.no_grad():
            nn.init.eye_(self.proj.weight)
        self.register_buffer("atractor_objetivo", torch.ones(1, hidden_size) * 0.5)

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, **kwargs):
        if inputs_embeds is not None:
            x = inputs_embeds
        else:
            x = self.embed(input_ids)

        if self.modo == "convergente":
            # Converge suavemente hacia el atractor sano sin estancarse en identidad pura
            h_base = self.proj(x[:, -1:, :])
            h_out = 0.85 * h_base + 0.15 * self.atractor_objetivo.unsqueeze(1)
        elif self.modo == "estancado":
            # Atractor degenerado: devuelve exactamente el mismo vector en cada paso
            h_out = self.atractor_objetivo.unsqueeze(1).expand(x.shape[0], 1, -1).clone()
        elif self.modo == "explosivo":
            h_out = x[:, -1:, :] * 500.0
        else:
            h_out = self.proj(x[:, -1:, :])

        paso = (past_key_values or 0) + 1
        return SimpleNamespace(
            last_hidden_state=h_out,
            hidden_states=(h_out,),
            past_key_values=paso,
        )


def test_bucle_continuo_converge_en_cuenca_sana_y_autoriza_texto():
    torch.manual_seed(11)
    hidden = 64
    modelo = MockTransformerRecurrente(hidden_size=hidden, modo="convergente")
    buffer = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=16)
    buffer.registrar_unidad("contexto_ast", torch.randn(hidden))

    bucle = BuclePensamientoContinuo(hidden_size=hidden, buffer_vivo=buffer, rms_latente=0.5)
    ids = torch.tensor([[1, 2, 3]])

    res = bucle.pensar_en_continuo(modelo, input_ids=ids, max_ciclos_latentes=6, detener_al_converger=True)

    assert res.toxico is False
    assert res.accion_recomendada == "EMITIR_TEXTO"
    assert 1 <= res.ciclos_ejecutados <= 6
    assert "contexto_ast" in res.relevancia_memorias
    assert res.past_key_values == res.ciclos_ejecutados + 1


def test_bucle_continuo_detecta_atractor_degenerado_y_activa_cortafuegos():
    torch.manual_seed(12)
    hidden = 64
    modelo = MockTransformerRecurrente(hidden_size=hidden, modo="estancado")
    bucle = BuclePensamientoContinuo(hidden_size=hidden, rms_latente=0.5)

    res = bucle.pensar_en_continuo(
        modelo,
        input_ids=torch.tensor([[4, 5]]),
        max_ciclos_latentes=5,
        detener_al_converger=True,
    )

    assert res.toxico is True
    assert res.accion_recomendada == "FALLBACK_SEGURO_TEXTO"
    assert res.ciclos_ejecutados == 1
    assert "degenerado" in res.historial_diagnosticos[0].motivo.lower()


def test_bucle_continuo_detecta_explosion_numerica_en_paso_1():
    torch.manual_seed(13)
    hidden = 64
    modelo = MockTransformerRecurrente(hidden_size=hidden, modo="explosivo")
    bucle = BuclePensamientoContinuo(hidden_size=hidden, rms_latente=0.5)

    res = bucle.pensar_en_continuo(
        modelo,
        input_ids=torch.tensor([[7, 8]]),
        max_ciclos_latentes=4,
    )

    assert res.toxico is True
    assert res.accion_recomendada == "FALLBACK_SEGURO_TEXTO"
    assert res.ciclos_ejecutados == 1
