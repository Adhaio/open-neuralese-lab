from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.filtro_estabilidad import DiagnosticoCuencaOOD, FiltroOrtogonalOutliers
from src.layer_probe import PerfilCapasONP


@dataclass
class UnidadMemoriaActiva:
    """Entrada indexada en el sustrato vivo (sin asumir inyeccion estatica directa)."""
    clave: str
    vector_semilla: torch.Tensor
    metadatos: dict[str, Any] = field(default_factory=dict)


class OperadorNegociacionLatente(nn.Module):
    """
    Micro-operador dinamico (ONP-v3).
    En lugar de inyectar un tensor estatico congelado, negocia una derivada de transicion
    (delta_h) condicionada al estado oculto actual de la sesion mediante atencion cruzada
    en cuello de botella + puerta residual acotada.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 256,
        presion_maxima: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.presion_maxima = float(presion_maxima)

        self.proj_sesion = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
        self.proj_memoria_k = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
        self.proj_memoria_v = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
        self.proj_salida = nn.Linear(self.bottleneck_dim, self.hidden_size, bias=False)

        # Puerta escalar aprendible inicializada conservadoramente
        self.gate_logits = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        estado_sesion: torch.Tensor,
        banco_memorias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        estado_sesion: (B, D) o (D,)
        banco_memorias: (M, D)
        Retorna: (delta_h_negociado, pesos_atencion)
        """
        squeeze_1d = estado_sesion.ndim == 1
        h = estado_sesion.float().unsqueeze(0) if squeeze_1d else estado_sesion.float()
        mem = banco_memorias.float().to(device=h.device)

        q = self.proj_sesion(h)  # (B, d_b)
        k = self.proj_memoria_k(mem)  # (M, d_b)
        v = self.proj_memoria_v(mem)  # (M, d_b)

        escala = self.bottleneck_dim ** -0.5
        scores = torch.matmul(q, k.T) * escala  # (B, M)
        pesos = F.softmax(scores, dim=-1)

        contexto = torch.matmul(pesos, v)  # (B, d_b)
        impulso_bruto = self.proj_salida(F.silu(contexto))  # (B, D)

        # Derivada de transicion relativa al estado en curso (inercia, no reemplazo)
        gate = torch.sigmoid(self.gate_logits) * self.presion_maxima
        delta_h = gate * (impulso_bruto - 0.1 * h)

        if squeeze_1d:
            delta_h = delta_h.squeeze(0)
            pesos = pesos.squeeze(0)
        return delta_h.to(dtype=estado_sesion.dtype), pesos


class BufferEstadoVivo(nn.Module):
    """
    Sustrato dinamico continuo (ONP-v3).
    Reemplaza los cartuchos estaticos por un buffer en memoria RAM/VRAM gobernado por:
      - OperadorNegociacionLatente (adapta la memoria al contexto activo de la sesion)
      - FiltroOrtogonalOutliers (elimina dimensiones masivas y estabiliza la norma RMS)
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 256,
        presion_maxima: float = 0.25,
        num_componentes_outlier: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.operador = OperadorNegociacionLatente(
            hidden_size=self.hidden_size,
            bottleneck_dim=bottleneck_dim,
            presion_maxima=presion_maxima,
        )
        self.filtro = FiltroOrtogonalOutliers(
            hidden_size=self.hidden_size,
            num_componentes_outlier=num_componentes_outlier,
        )
        self._unidades: dict[str, UnidadMemoriaActiva] = {}

    def registrar_unidad(
        self,
        clave: str,
        vector_semilla: torch.Tensor,
        metadatos: dict[str, Any] | None = None,
    ) -> None:
        if vector_semilla.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Dimension incompatible: esperado {self.hidden_size}, recibido {vector_semilla.shape[-1]}."
            )
        vec = vector_semilla.detach().float().reshape(-1, self.hidden_size).mean(dim=0).cpu()
        self._unidades[clave] = UnidadMemoriaActiva(
            clave=clave,
            vector_semilla=vec,
            metadatos=dict(metadatos or {}),
        )

    def total_unidades(self) -> int:
        return len(self._unidades)

    def limpiar(self) -> None:
        self._unidades.clear()

    def negociar_impulso(
        self,
        estado_sesion: torch.Tensor,
        perfil_capas: PerfilCapasONP | None = None,
        idx_capa: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Genera un impulso direccional vivo (delta_h) adaptado al estado actual y filtrado.
        Retorna (delta_h_seguro, mapa_relevancia_por_clave).
        """
        if not self._unidades:
            return torch.zeros_like(estado_sesion), {}

        claves = list(self._unidades.keys())
        banco = torch.stack([self._unidades[k].vector_semilla for k in claves], dim=0)

        delta_bruto, pesos = self.operador(estado_sesion, banco)

        rms_objetivo = None
        if perfil_capas is not None:
            if idx_capa is not None and idx_capa in perfil_capas.rms_por_capa:
                rms_objetivo = perfil_capas.rms_por_capa[idx_capa] * self.operador.presion_maxima
            else:
                rms_objetivo = perfil_capas.escala_inyeccion_recomendada

        delta_seguro = self.filtro(delta_bruto, rms_destino=rms_objetivo)

        pesos_1d = pesos.detach().float().reshape(-1, len(claves)).mean(dim=0)
        relevancia = {claves[i]: round(float(pesos_1d[i].item()), 6) for i in range(len(claves))}
        return delta_seguro, relevancia

    @torch.no_grad()
    def actualizar_con_momentum(
        self,
        clave: str,
        nuevo_vector: torch.Tensor,
        momentum: float = 0.85,
    ) -> None:
        """
        Actualizacion online por EMA (Exponential Moving Average) para evitar covariate shift
        entre las anclas iniciales y las trayectorias reales de la sesion en curso.
        """
        if not (0.0 <= momentum < 1.0):
            raise ValueError("momentum debe estar en [0.0, 1.0).")
        if clave not in self._unidades:
            self.registrar_unidad(clave, nuevo_vector)
            return

        vec_nuevo = nuevo_vector.detach().float().reshape(-1, self.hidden_size).mean(dim=0).cpu()
        vec_actual = self._unidades[clave].vector_semilla
        actualizado = momentum * vec_actual + (1.0 - momentum) * vec_nuevo
        self._unidades[clave].vector_semilla = actualizado

    @torch.no_grad()
    def negociar_con_auditoria_ood(
        self,
        estado_sesion: torch.Tensor,
        vector_consulta_semantica: torch.Tensor | None = None,
        perfil_capas: PerfilCapasONP | None = None,
        idx_capa: int | None = None,
        umbral_similitud_min: float = 0.25,
        umbral_entropia_max: float = 0.96,
        umbral_energia_min: float = 0.20,
        umbral_energia_max: float = 3.00,
    ) -> tuple[torch.Tensor, dict[str, float], DiagnosticoCuencaOOD]:
        if not self._unidades:
            diag_vacio = self.filtro.evaluar_confianza_cuenca(
                estado_sesion,
                torch.empty(0, self.hidden_size),
            )
            return torch.zeros_like(estado_sesion), {}, diag_vacio

        claves = list(self._unidades.keys())
        banco = torch.stack([self._unidades[k].vector_semilla for k in claves], dim=0).to(estado_sesion.device)
        consulta = vector_consulta_semantica if vector_consulta_semantica is not None else estado_sesion

        _, pesos_consulta = self.operador(consulta, banco)
        diag_ood = self.filtro.evaluar_confianza_cuenca(
            vector_consulta=consulta,
            anclas_conocidas=banco,
            pesos_atencion=pesos_consulta,
            umbral_similitud_min=umbral_similitud_min,
            umbral_entropia_max=umbral_entropia_max,
            umbral_energia_min=umbral_energia_min,
            umbral_energia_max=umbral_energia_max,
        )

        if not diag_ood.dentro_de_cuenca:
            return torch.zeros_like(estado_sesion), {}, diag_ood

        delta_seguro, relevancia = self.negociar_impulso(
            estado_sesion,
            perfil_capas=perfil_capas,
            idx_capa=idx_capa,
        )
        return delta_seguro, relevancia, diag_ood
