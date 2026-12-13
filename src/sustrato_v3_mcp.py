import time
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers

SUSTRATO_TEL_DEFAULT = Path("artifacts/sustrato_telemetria_onp_v3.pt")
SUSTRATO_VIS_DEFAULT = Path("artifacts/sustrato_vision_onp_v3.pt")

def resumir_diagnostico_legible(resultado: dict[str, Any]) -> str:
    """Formatea el dict de diagnostico de inferir_continuo en una unica linea legible.

    Determinista: solo lee claves del dict, sin relog, sin aleatoriedad y sin E/S.
    Cubre estado=CONSENSO_LATENTE_VALIDO (accion recomendada) y estado=ABSTENCION_SEGURA
    (accion global / tipo de rechazo).
    """
    if not isinstance(resultado, dict):
        raise TypeError("resumir_diagnostico_legible espera un dict de diagnostico ONP-v3.0.")

    estado = str(resultado.get("estado", "ESTADO_DESCONOCIDO"))
    confianza = float(resultado.get("confianza_cuenca", 0.0))
    latencia = float(resultado.get("latencia_ms", 0.0))

    if estado == "CONSENSO_LATENTE_VALIDO":
        accion = str(resultado.get("accion_recomendada", resultado.get("accion_global", "SIN_ACCION")))
        detalle = f"accion={accion}"
    elif estado == "ABSTENCION_SEGURA":
        accion = str(resultado.get("accion_global", "SIN_ACCION"))
        tipo_rechazo = str(resultado.get("tipo_rechazo", "RECHAZO_SIN_ESPECIFICAR"))
        detalle = f"accion={accion}, rechazo={tipo_rechazo}"
    else:
        detalle = "accion=SIN_ACCION"

    return (
        f"[ONP-v3.0] {estado} | {detalle} | "
        f"confianza={confianza:.4f} | latencia={latencia:.3f}ms"
    )

class CodificadorSemillaONPv3(nn.Module):
    def __init__(self, dim_in: int, hidden_size: int = 5120, bottleneck: int = 512) -> None:
        super().__init__()
        self.dim_in = int(dim_in)
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.net = nn.Sequential(
            nn.Linear(self.dim_in, self.bottleneck),
            nn.LayerNorm(self.bottleneck),
            nn.GELU(),
            nn.Linear(self.bottleneck, self.hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class SustratoVivoONPv3:
    def __init__(
        self,
        modalidad: str,
        dim_in: int,
        hidden_size: int,
        acciones: list[str],
        anclas: torch.Tensor,
        h_sesion_base: torch.Tensor,
        codificador: CodificadorSemillaONPv3,
        buffer: BufferEstadoVivo,
        filtro: FiltroOrtogonalOutliers,
        rms_latente: float = 1.0,
        umbral_sim_cuenca: float = 0.45,
        umbral_energia_min: float = 0.25,
        umbral_energia_max: float = 3.00,
    ) -> None:
        self.modalidad = str(modalidad)
        self.dim_in = int(dim_in)
        self.hidden_size = int(hidden_size)
        self.acciones = list(acciones)
        self.anclas = anclas.detach().float().cpu()
        self.h_sesion_base = h_sesion_base.detach().float().cpu().reshape(1, self.hidden_size)
        self.codificador = codificador.eval().cpu()
        self.buffer = buffer.eval().cpu()
        self.filtro = filtro.eval().cpu()
        self.rms_latente = float(rms_latente)
        self.umbral_sim_cuenca = float(umbral_sim_cuenca)
        self.umbral_energia_min = float(umbral_energia_min)
        self.umbral_energia_max = float(umbral_energia_max)
        self._centroide = self.anclas.mean(dim=0, keepdim=True)
        self._anclas_centradas = F.normalize(self.anclas - self._centroide, dim=-1)
    def guardar(self, ruta: str | Path) -> Path:
        destino = Path(ruta)
        destino.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol_version": "ONP-v3.0",
            "modalidad": self.modalidad,
            "dim_in": self.dim_in,
            "hidden_size": self.hidden_size,
            "bottleneck_codificador": self.codificador.bottleneck,
            "bottleneck_operador": self.buffer.operador.bottleneck_dim,
            "acciones": self.acciones,
            "anclas": self.anclas,
            "h_sesion_base": self.h_sesion_base,
            "rms_latente": self.rms_latente,
            "umbral_sim_cuenca": self.umbral_sim_cuenca,
            "umbral_energia_min": self.umbral_energia_min,
            "umbral_energia_max": self.umbral_energia_max,
            "codificador_state": self.codificador.state_dict(),
            "buffer_state": self.buffer.state_dict(),
            "filtro_state": self.filtro.state_dict(),
        }
        torch.save(payload, destino)
        return destino

    @classmethod
    def cargar(cls, ruta: str | Path) -> "SustratoVivoONPv3":
        p = Path(ruta)
        if not p.exists():
            raise FileNotFoundError(f"No existe sustrato ONP-v3 en: {p}")
        data = torch.load(p, map_location="cpu", weights_only=True)
        if data.get("protocol_version") != "ONP-v3.0":
            raise ValueError("Artefacto incompatible: se requiere protocol_version='ONP-v3.0'.")

        dim_in = int(data["dim_in"])
        hidden_size = int(data["hidden_size"])
        acciones = list(data["acciones"])
        anclas = data["anclas"].float()

        codificador = CodificadorSemillaONPv3(
            dim_in=dim_in,
            hidden_size=hidden_size,
            bottleneck=int(data.get("bottleneck_codificador", 512)),
        )
        codificador.load_state_dict(data["codificador_state"])

        filtro_state = data.get("filtro_state", {})
        base_out = filtro_state.get("base_outliers")
        num_comp_outlier = int(base_out.shape[1]) if isinstance(base_out, torch.Tensor) and base_out.ndim == 2 else 8

        buffer = BufferEstadoVivo(
            hidden_size=hidden_size,
            bottleneck_dim=int(data.get("bottleneck_operador", 256)),
            num_componentes_outlier=num_comp_outlier,
        )
        for c in range(len(acciones)):
            buffer.registrar_unidad(f"clase_{c}", anclas[c], {"accion": acciones[c]})
        buffer.load_state_dict(data["buffer_state"], strict=False)

        filtro = FiltroOrtogonalOutliers(
            hidden_size=hidden_size,
            num_componentes_outlier=num_comp_outlier,
            rms_objetivo=float(data.get("rms_latente", 1.0)),
        )
        filtro.load_state_dict(filtro_state, strict=False)

        return cls(
            modalidad=str(data["modalidad"]),
            dim_in=dim_in,
            hidden_size=hidden_size,
            acciones=acciones,
            anclas=anclas,
            h_sesion_base=data["h_sesion_base"].float(),
            codificador=codificador,
            buffer=buffer,
            filtro=filtro,
            rms_latente=float(data.get("rms_latente", 1.0)),
            umbral_sim_cuenca=float(data.get("umbral_sim_cuenca", 0.45)),
            umbral_energia_min=float(data.get("umbral_energia_min", 0.25)),
            umbral_energia_max=float(data.get("umbral_energia_max", 3.00)),
        )
    @staticmethod
    def validar_cohesion_latente(
        relevancia_memorias: dict[str, float],
        clase_predicha_id: int,
        umbral_disonancia: float = 0.50,
    ) -> tuple[bool, str]:
        if not relevancia_memorias:
            return True, "COHESION_VALIDA"
        clave_top, peso_top = max(relevancia_memorias.items(), key=lambda kv: kv[1])
        if clave_top.startswith("clase_") and peso_top >= umbral_disonancia:
            clase_atendida_id = int(clave_top.split("_", 1)[1])
            if clase_atendida_id != clase_predicha_id:
                return False, f"DISONANCIA_INTERNA: Atendio a clase {clase_atendida_id} (p={peso_top:.2f}) pero predijo clase {clase_predicha_id}."
        return True, "COHESION_VALIDA"

    @torch.no_grad()
    def inferir_continuo(self, datos_sensor: list[float], actualizar_memoria: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        if len(datos_sensor) != self.dim_in:
            raise ValueError(f"Dimension de entrada invalida: esperado {self.dim_in}, recibido {len(datos_sensor)}.")

        x = torch.tensor(datos_sensor, dtype=torch.float32).unsqueeze(0)
        max_abs_sensor = float(x.abs().max().item())
        var_sensor = float(torch.var(x, unbiased=False).item()) if x.numel() > 1 else 1.0
        if torch.isnan(x).any() or torch.isinf(x).any() or var_sensor < 1e-6 or max_abs_sensor > 25.0:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            tipo = "ANOMALIA_ESTATICA_SENSOR_CLAVADO" if var_sensor < 1e-6 else "SATURACION_SENSOR_FUERA_DE_RANGO"
            return {"protocolo": "ONP-v3.0", "estado": "ABSTENCION_SEGURA", "accion_global": "FALLBACK_SEGURO_TEXTO", "tipo_rechazo": tipo, "modalidad": self.modalidad, "motivo": f"{tipo}: var={var_sensor:.2e}, max_abs={max_abs_sensor:.2f}.", "confianza_cuenca": 0.0, "ratio_energia": round(max_abs_sensor, 4), "latencia_ms": ms, "vram_mb": 0}

        semilla = self.codificador(x)
        estado_mixto = self.h_sesion_base + 0.65 * semilla
        delta_vivo, relevancia, diag_ood = self.buffer.negociar_con_auditoria_ood(
            estado_sesion=estado_mixto, vector_consulta_semantica=semilla, umbral_similitud_min=self.umbral_sim_cuenca, umbral_entropia_max=0.995, umbral_energia_min=self.umbral_energia_min, umbral_energia_max=self.umbral_energia_max
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not diag_ood.dentro_de_cuenca:
            return {"protocolo": "ONP-v3.0", "estado": "ABSTENCION_SEGURA", "accion_global": "FALLBACK_SEGURO_TEXTO", "tipo_rechazo": "FUERA_DE_CUENCA_OOD", "modalidad": self.modalidad, "motivo": diag_ood.motivo, "confianza_cuenca": diag_ood.similitud_max_ancla, "ratio_energia": diag_ood.ratio_energia, "latencia_ms": ms, "vram_mb": 0}

        h_final = self.filtro(estado_mixto + delta_vivo, rms_destino=self.rms_latente)
        h_centrado = F.normalize(h_final - self._centroide, dim=-1)
        pred_idx = int(torch.argmax((h_centrado @ self._anclas_centradas.T).squeeze(0)).item())
        s_vec = (h_centrado @ self._anclas_centradas.T).squeeze(0); t2 = torch.topk(s_vec, k=min(2, s_vec.numel())).values; margen = float((t2[0] - t2[1]).item()) if t2.numel() > 1 else 1.0; cohesivo, motivo_coh = (margen >= 0.04, f'Margen atractor insuficiente ({margen:.4f} < 0.04)')
        if not cohesivo:
            return {"protocolo": "ONP-v3.0", "estado": "ABSTENCION_SEGURA", "accion_global": "FALLBACK_SEGURO_TEXTO", "tipo_rechazo": "DISONANCIA_COGNITIVA_INTERNA", "modalidad": self.modalidad, "motivo": motivo_coh, "confianza_cuenca": diag_ood.similitud_max_ancla, "ratio_energia": diag_ood.ratio_energia, "latencia_ms": ms, "vram_mb": 0}

        if actualizar_memoria:
            self.buffer.actualizar_con_momentum(f"clase_{pred_idx}", h_final.squeeze(0), momentum=0.998)
        return {"protocolo": "ONP-v3.0", "estado": "CONSENSO_LATENTE_VALIDO", "accion_global": "EMITIR_RESOLUCION_LATENTE", "modalidad": self.modalidad, "accion_recomendada": self.acciones[pred_idx], "clase_id": pred_idx, "confianza_cuenca": diag_ood.similitud_max_ancla, "ratio_energia": diag_ood.ratio_energia, "relevancia_memorias": relevancia, "trayectoria_toxica": False, "latencia_ms": ms, "vram_mb": 0}