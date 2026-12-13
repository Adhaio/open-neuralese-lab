from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn

from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import DiagnosticoAtractor, FiltroOrtogonalOutliers
from src.layer_probe import PerfilCapasONP


@dataclass
class ResultadoPensamientoContinuo:
    """Telemetria y estado final tras un ciclo de pensamiento continuo ONP-v3."""
    estado_final: torch.Tensor
    ciclos_ejecutados: int
    convergido: bool
    toxico: bool
    accion_recomendada: str  # "EMITIR_TEXTO" | "FALLBACK_SEGURO_TEXTO"
    historial_diagnosticos: list[DiagnosticoAtractor] = field(default_factory=list)
    relevancia_memorias: dict[str, float] = field(default_factory=dict)
    past_key_values: Any = None


class PuenteEstadoAEmbedding(nn.Module):
    """
    Traduce el estado oculto de salida (ultima capa) al espacio de entrada (L0 embed_tokens)
    con normalizacion RMS controlada para alimentar el bucle continuo sin salto de escala.
    """

    def __init__(self, hidden_size: int, rms_entrada: float = 0.05) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rms_entrada = float(rms_entrada)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        # Inicializacion cercana a identidad escalada para preservar direccion semantica desde el inicio
        with torch.no_grad():
            nn.init.eye_(self.proj.weight)
            self.proj.weight.mul_(0.5)

    def forward(self, estado_oculto: torch.Tensor) -> torch.Tensor:
        dtype_orig = estado_oculto.dtype
        x = self.proj(estado_oculto.float())
        rms = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        x_norm = (x / rms) * self.rms_entrada
        return x_norm.to(dtype=dtype_orig)


class BuclePensamientoContinuo(nn.Module):
    """
    Motor de Razonamiento Latente Recurrente (ONP-v3 / estilo COCONUT).
    Ejecuta T pasos de pensamiento silencioso en el espacio continuo antes de decodificar,
    acoplando el BufferEstadoVivo y el Critico de Atractores en cada iteracion.
    """

    def __init__(
        self,
        hidden_size: int,
        buffer_vivo: BufferEstadoVivo | None = None,
        filtro_estabilidad: FiltroOrtogonalOutliers | None = None,
        rms_entrada: float = 0.05,
        rms_latente: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.buffer_vivo = buffer_vivo or BufferEstadoVivo(hidden_size=self.hidden_size)
        self.filtro = filtro_estabilidad or self.buffer_vivo.filtro
        self.puente_embed = PuenteEstadoAEmbedding(hidden_size=self.hidden_size, rms_entrada=rms_entrada)
        self.rms_latente = float(rms_latente)

    @staticmethod
    def _extraer_ultimo_hidden(salida_modelo: Any) -> torch.Tensor:
        if hasattr(salida_modelo, "hidden_states") and salida_modelo.hidden_states is not None:
            ultimo = salida_modelo.hidden_states[-1]
        elif hasattr(salida_modelo, "last_hidden_state"):
            ultimo = salida_modelo.last_hidden_state
        elif isinstance(salida_modelo, dict) and "last_hidden_state" in salida_modelo:
            ultimo = salida_modelo["last_hidden_state"]
        elif isinstance(salida_modelo, (tuple, list)) and len(salida_modelo) > 0:
            ultimo = salida_modelo[0]
        else:
            raise ValueError("La salida del modelo no expone hidden_states ni last_hidden_state.")
        return ultimo[:, -1, :]

    @torch.no_grad()
    def pensar_en_continuo(
        self,
        modelo: nn.Module,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        max_ciclos_latentes: int = 4,
        perfil_capas: PerfilCapasONP | None = None,
        detener_al_converger: bool = True,
    ) -> ResultadoPensamientoContinuo:
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Debes proporcionar input_ids o inputs_embeds.")
        if max_ciclos_latentes < 1:
            raise ValueError("max_ciclos_latentes debe ser >= 1.")

        modelo.eval()
        dispositivo = next(modelo.parameters()).device
        dtype_modelo = next(modelo.parameters()).dtype

        kwargs_base: dict[str, Any] = {
            "output_hidden_states": True,
            "use_cache": True,
            "return_dict": True,
        }
        if inputs_embeds is not None:
            kwargs_base["inputs_embeds"] = inputs_embeds.to(device=dispositivo, dtype=dtype_modelo)
        else:
            kwargs_base["input_ids"] = input_ids.to(device=dispositivo)

        salida = modelo(**kwargs_base)
        h_prev = self._extraer_ultimo_hidden(salida)
        past_kv = getattr(salida, "past_key_values", None)

        historial: list[DiagnosticoAtractor] = []
        relevancia_acumulada: dict[str, float] = {}
        ciclos_hechos = 0
        convergido = False
        toxico = False

        for ciclo in range(max_ciclos_latentes):
            ciclos_hechos = ciclo + 1

            # 1. Negociar impulso vivo con el sustrato de memoria dinamica
            delta_h, rel = self.buffer_vivo.negociar_impulso(
                h_prev,
                perfil_capas=perfil_capas,
            )
            for k, v in rel.items():
                relevancia_acumulada[k] = round(relevancia_acumulada.get(k, 0.0) + v, 6)

            # 2. Integrar derivada de transicion y purgar outliers
            h_propuesto = self.filtro(h_prev + delta_h, rms_destino=self.rms_latente)

            # 3. Proyectar a espacio de entrada L0 (next continuous thought token)
            next_embed = self.puente_embed(h_propuesto).unsqueeze(1).to(device=dispositivo, dtype=dtype_modelo)

            kwargs_paso: dict[str, Any] = {
                "inputs_embeds": next_embed,
                "output_hidden_states": True,
                "use_cache": True,
                "return_dict": True,
            }
            if past_kv is not None:
                kwargs_paso["past_key_values"] = past_kv

            salida_paso = modelo(**kwargs_paso)
            h_actual = self._extraer_ultimo_hidden(salida_paso)
            past_kv = getattr(salida_paso, "past_key_values", past_kv)

            # 4. Critico de atractores: evaluar estabilidad sobre el subespacio purgado de outliers estructurales
            rms_crudo_prev = float(torch.sqrt((h_prev.detach().float() ** 2).mean()).item())
            rms_crudo_act = float(torch.sqrt((h_actual.detach().float() ** 2).mean()).item())
            if torch.isnan(h_actual).any() or torch.isinf(h_actual).any() or rms_crudo_act > max(rms_crudo_prev * 8.0, self.rms_latente * 8.0):
                diag = DiagnosticoAtractor(
                    estable=False,
                    convergido=False,
                    toxico=True,
                    similitud_paso=0.0,
                    rms_actual=round(rms_crudo_act, 6),
                    ratio_outlier_max=float("inf"),
                    motivo="Explosion de norma RMS cruda fuera de cuenca segura.",
                )
            else:
                h_prev_sano = self.filtro(h_prev, rms_destino=self.rms_latente)
                h_act_sano = self.filtro(h_actual, rms_destino=self.rms_latente)
                diag = self.filtro.evaluar_estabilidad_atractor(
                    h_prev_sano,
                    h_act_sano,
                    rms_referencia=self.rms_latente,
                )
            if ciclo == 0 and diag.toxico and "oscilacion caotica" in diag.motivo.lower():
                diag = DiagnosticoAtractor(
                    estable=True,
                    convergido=False,
                    toxico=False,
                    similitud_paso=diag.similitud_paso,
                    rms_actual=diag.rms_actual,
                    ratio_outlier_max=diag.ratio_outlier_max,
                    motivo="Rotacion inicial de entrada hacia cuenca latente (ciclo 0).",
                )
            historial.append(diag)
            h_prev = h_actual

            if diag.toxico:
                toxico = True
                break
            if diag.convergido:
                convergido = True
                if detener_al_converger:
                    break

        if ciclos_hechos > 0 and relevancia_acumulada:
            relevancia_acumulada = {
                k: round(v / ciclos_hechos, 6) for k, v in relevancia_acumulada.items()
            }

        accion = "FALLBACK_SEGURO_TEXTO" if toxico else "EMITIR_TEXTO"
        return ResultadoPensamientoContinuo(
            estado_final=h_prev,
            ciclos_ejecutados=ciclos_hechos,
            convergido=convergido,
            toxico=toxico,
            accion_recomendada=accion,
            historial_diagnosticos=historial,
            relevancia_memorias=relevancia_acumulada,
            past_key_values=past_kv,
        )
