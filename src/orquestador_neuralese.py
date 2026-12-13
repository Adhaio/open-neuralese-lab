from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.bucle_continuo import BuclePensamientoContinuo, ResultadoPensamientoContinuo
from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.layer_probe import PerfilCapasONP


@dataclass
class ResultadoOrquestacionONP:
    """Salida consolidada del ecosistema multi-agente latente (Perceptor -> Thinkers -> Critico)."""
    estado_consenso: torch.Tensor
    cohesion_inter_agentes: float
    consenso_valido: bool
    accion_global: str  # "CONSENSO_LATENTE_VALIDO" | "FALLBACK_SEGURO_TEXTO"
    ramas_activas: int
    ramas_toxicas: int
    resultados_thinkers: list[ResultadoPensamientoContinuo] = field(default_factory=list)
    motivo_critico: str = ""


class OrquestadorSimbioticoONP:
    """
    Orquestador Multi-Agente en Espacio Latente Compartido (ONP-v3):
      1. Perceptor: extrae y registra la semilla contextual en BufferEstadoVivo.
      2. Thinkers (N ramas): razonan en paralelo mediante BuclePensamientoContinuo.
      3. Critico Latente: verifica cohesion geometrica entre ramas y ausencia de atractores toxicos
         antes de permitir decodificacion a texto o envio por puente MCP.
    """

    def __init__(
        self,
        hidden_size: int,
        num_thinkers: int = 2,
        umbral_cohesion_minima: float = 0.75,
        rms_latente: float = 1.0,
    ) -> None:
        if num_thinkers < 1:
            raise ValueError("num_thinkers debe ser >= 1.")
        self.hidden_size = int(hidden_size)
        self.num_thinkers = int(num_thinkers)
        self.umbral_cohesion_minima = float(umbral_cohesion_minima)
        self.rms_latente = float(rms_latente)

        self.buffer_compartido = BufferEstadoVivo(hidden_size=self.hidden_size)
        self.filtro_critico = FiltroOrtogonalOutliers(
            hidden_size=self.hidden_size,
            rms_objetivo=self.rms_latente,
        )
        self.thinkers = [
            BuclePensamientoContinuo(
                hidden_size=self.hidden_size,
                buffer_vivo=self.buffer_compartido,
                rms_latente=self.rms_latente,
            )
            for _ in range(self.num_thinkers)
        ]

    @torch.no_grad()
    def percibir_y_registrar(
        self,
        modelo_perceptor: nn.Module,
        input_ids: torch.Tensor,
        clave_memoria: str = "percepcion_actual",
        metadatos: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Fase Perceptor: codifica la entrada a estado oculto y nutre el sustrato vivo."""
        modelo_perceptor.eval()
        dispositivo = next(modelo_perceptor.parameters()).device
        salida = modelo_perceptor(
            input_ids=input_ids.to(device=dispositivo),
            output_hidden_states=True,
            return_dict=True,
        )
        estado = BuclePensamientoContinuo._extraer_ultimo_hidden(salida)
        self.buffer_compartido.registrar_unidad(clave_memoria, estado, metadatos=metadatos)
        return estado

    @torch.no_grad()
    def ejecutar_sesion_simbiotica(
        self,
        modelos_thinkers: list[nn.Module],
        input_ids: torch.Tensor,
        max_ciclos_latentes: int = 4,
        perfil_capas: PerfilCapasONP | None = None,
    ) -> ResultadoOrquestacionONP:
        if len(modelos_thinkers) != self.num_thinkers:
            raise ValueError(
                f"Se esperaban {self.num_thinkers} modelos thinker, recibidos {len(modelos_thinkers)}."
            )

        resultados: list[ResultadoPensamientoContinuo] = []
        estados_sanos: list[torch.Tensor] = []
        toxicos = 0

        # Fase Thinkers: ejecucion de pensamiento continuo por rama
        for idx, modelo in enumerate(modelos_thinkers):
            res = self.thinkers[idx].pensar_en_continuo(
                modelo=modelo,
                input_ids=input_ids,
                max_ciclos_latentes=max_ciclos_latentes,
                perfil_capas=perfil_capas,
                detener_al_converger=True,
            )
            resultados.append(res)
            if res.toxico:
                toxicos += 1
            else:
                estados_sanos.append(res.estado_final.detach().float())

        # Fase Critico Latente: evaluacion de seguridad y cohesion inter-agente
        if not estados_sanos:
            cero = torch.zeros(input_ids.shape[0], self.hidden_size, dtype=torch.float32)
            return ResultadoOrquestacionONP(
                estado_consenso=cero,
                cohesion_inter_agentes=0.0,
                consenso_valido=False,
                accion_global="FALLBACK_SEGURO_TEXTO",
                ramas_activas=self.num_thinkers,
                ramas_toxicas=toxicos,
                resultados_thinkers=resultados,
                motivo_critico="Todas las ramas cayeron en atractores toxicos o inestables.",
            )

        if len(estados_sanos) == 1:
            cohesion = 1.0 if toxicos == 0 else 0.5
            consenso_bruto = estados_sanos[0]
        else:
            apilados = torch.stack(estados_sanos, dim=0)  # (K, B, D)
            consenso_bruto = apilados.mean(dim=0)
            sims = [
                float(F.cosine_similarity(e, consenso_bruto, dim=-1).mean().item())
                for e in estados_sanos
            ]
            cohesion = sum(sims) / len(sims)

        consenso_limpio = self.filtro_critico(consenso_bruto, rms_destino=self.rms_latente)
        consenso_ok = (toxicos == 0) and (cohesion >= self.umbral_cohesion_minima)

        if consenso_ok:
            motivo = f"Consenso latente verificado (cohesion={cohesion:.4f}, 0 ramas toxicas)."
            accion = "CONSENSO_LATENTE_VALIDO"
        else:
            motivo = (
                f"Divergencia o inestabilidad detectada (cohesion={cohesion:.4f}, "
                f"ramas_toxicas={toxicos}/{self.num_thinkers})."
            )
            accion = "FALLBACK_SEGURO_TEXTO"

        return ResultadoOrquestacionONP(
            estado_consenso=consenso_limpio,
            cohesion_inter_agentes=round(cohesion, 6),
            consenso_valido=consenso_ok,
            accion_global=accion,
            ramas_activas=self.num_thinkers,
            ramas_toxicas=toxicos,
            resultados_thinkers=resultados,
            motivo_critico=motivo,
        )
