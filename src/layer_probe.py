from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn

@dataclass
class PerfilCapasONP:
    """Perfil de inyeccion adaptativa por profundidad relativa para un modelo Transformer."""
    arquitectura: str
    total_capas: int
    hidden_size: int
    capa_inicio: int
    capa_corte: int
    inicio_ratio: float
    corte_ratio: float
    rms_por_capa: dict[int, float]
    escala_inyeccion_recomendada: float

    def to_manifest(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_manifest(cls, data: dict[str, Any]) -> "PerfilCapasONP":
        rms_raw = data.get("rms_por_capa", {})
        rms_int = {int(k): float(v) for k, v in rms_raw.items()}
        return cls(
            arquitectura=str(data["arquitectura"]),
            total_capas=int(data["total_capas"]),
            hidden_size=int(data["hidden_size"]),
            capa_inicio=int(data["capa_inicio"]),
            capa_corte=int(data["capa_corte"]),
            inicio_ratio=float(data.get("inicio_ratio", 0.12)),
            corte_ratio=float(data.get("corte_ratio", 0.70)),
            rms_por_capa=rms_int,
            escala_inyeccion_recomendada=float(data.get("escala_inyeccion_recomendada", 0.15)),
        )

class LayerProbe:
    """
    Escaner agnostico de profundidad relativa y geometria RMS (ONP-v2).
    Descubre automaticamente los bloques Transformer, mapea depth_ratio -> indice de capa
    y mide la norma RMS real del residual stream para calibrar inyecciones sin hardcodear capas.
    """

    @staticmethod
    def localizar_bloques_transformer(modelo: nn.Module) -> tuple[str, nn.ModuleList]:
        rutas_candidatas = [
            ("model.layers", lambda m: m.model.layers),
            ("transformer.h", lambda m: m.transformer.h),
            ("transformer.blocks", lambda m: m.transformer.blocks),
            ("transformer.core_block", lambda m: m.transformer.core_block),
            ("gpt_neox.layers", lambda m: m.gpt_neox.layers),
            ("layers", lambda m: m.layers),
        ]
        for nombre, getter in rutas_candidatas:
            try:
                bloques = getter(modelo)
                if isinstance(bloques, nn.ModuleList) and len(bloques) > 0:
                    return nombre, bloques
            except AttributeError:
                continue

        mejor_nombre = ""
        mejor_lista: nn.ModuleList | None = None
        for nombre, modulo in modelo.named_modules():
            if isinstance(modulo, nn.ModuleList) and len(modulo) > (len(mejor_lista) if mejor_lista else 0):
                mejor_nombre = nombre
                mejor_lista = modulo

        if mejor_lista is None or len(mejor_lista) == 0:
            raise ValueError("No se encontro ninguna ModuleList de bloques Transformer en el modelo.")
        return mejor_nombre, mejor_lista

    @staticmethod
    def inferir_hidden_size(modelo: nn.Module) -> int:
        cfg = getattr(modelo, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model", "dim"):
            if cfg is not None and hasattr(cfg, attr):
                val = getattr(cfg, attr)
                if isinstance(val, int) and val > 0:
                    return val
        for p in modelo.parameters():
            if p.ndim == 2:
                return int(p.shape[-1])
        raise ValueError("No se pudo inferir hidden_size del modelo.")

    @classmethod
    @torch.no_grad()
    def sondar_modelo(
        cls,
        modelo: nn.Module,
        entrada_dummy: dict[str, torch.Tensor],
        inicio_ratio: float = 0.12,
        corte_ratio: float = 0.70,
        presion_relativa: float = 0.15,
    ) -> PerfilCapasONP:
        modelo.eval()
        ruta_bloques, bloques = cls.localizar_bloques_transformer(modelo)
        total_capas = len(bloques)
        hidden_size = cls.inferir_hidden_size(modelo)

        min_inicio = 1 if (inicio_ratio > 0.0 and total_capas >= 2) else 0
        capa_inicio = max(min_inicio, min(total_capas - 1, round(total_capas * inicio_ratio)))
        capa_corte = max(capa_inicio + 1, min(total_capas, round(total_capas * corte_ratio)))

        rms_medido: dict[int, float] = {}
        hooks = []

        def _crear_hook(idx: int):
            def _hook(_mod, _inp, out):
                tensor_h = out[0] if isinstance(out, tuple) else out
                if isinstance(tensor_h, torch.Tensor) and tensor_h.numel() > 0:
                    rms = float(torch.sqrt((tensor_h.float() ** 2).mean()).item())
                    rms_medido[idx] = round(rms, 6)
            return _hook

        for idx, bloque in enumerate(bloques):
            hooks.append(bloque.register_forward_hook(_crear_hook(idx)))

        try:
            modelo(**entrada_dummy)
        finally:
            for h in hooks:
                h.remove()

        rms_en_inicio = rms_medido.get(capa_inicio, 1.0)
        escala_rec = round(rms_en_inicio * presion_relativa, 6)

        return PerfilCapasONP(
            arquitectura=f"{modelo.__class__.__name__} ({ruta_bloques})",
            total_capas=total_capas,
            hidden_size=hidden_size,
            capa_inicio=capa_inicio,
            capa_corte=capa_corte,
            inicio_ratio=inicio_ratio,
            corte_ratio=corte_ratio,
            rms_por_capa=rms_medido,
            escala_inyeccion_recomendada=escala_rec,
        )

    @staticmethod
    def normalizar_vector_a_capa(vector: torch.Tensor, perfil: PerfilCapasONP) -> torch.Tensor:
        v = vector.float()
        rms_actual = torch.sqrt((v ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        return (v / rms_actual) * perfil.escala_inyeccion_recomendada

class InyectorLatenteONP:
    """
    Inyector adaptativo por forward hooks (ONP-v2).
    Inyecta un vector latente en la ventana [perfil.capa_inicio, perfil.capa_corte)
    calibrando la presion por la norma RMS real de cada capa y limpiando hooks al salir.
    """

    def __init__(
        self,
        modelo: nn.Module,
        perfil: PerfilCapasONP,
        vector_latente: torch.Tensor,
        presion_relativa: float = 0.15,
        decaimiento_ventana: float = 0.0,
        max_pasadas_por_capa: int | None = None,
    ) -> None:
        if vector_latente.shape[-1] != perfil.hidden_size:
            raise ValueError(
                f"Dimension incompatible con hidden_size={perfil.hidden_size}: "
                f"recibido vector con ultima dimension {vector_latente.shape[-1]}."
            )
        if not (0.0 <= decaimiento_ventana < 1.0):
            raise ValueError("decaimiento_ventana debe estar en el rango [0.0, 1.0).")

        self.modelo = modelo
        self.perfil = perfil
        self.presion_relativa = float(presion_relativa)
        self.decaimiento_ventana = float(decaimiento_ventana)
        self.max_pasadas_por_capa = max_pasadas_por_capa

        v = vector_latente.detach().float()
        if v.ndim == 1:
            v = v.unsqueeze(0)
        rms_v = torch.sqrt((v ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        self._direccion_unitaria_rms = v / rms_v

        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self.capas_inyectadas: list[int] = []
        self.conteo_inyecciones: dict[int, int] = {}
        self.activo: bool = False

    @classmethod
    def desde_cartucho(
        cls,
        modelo: nn.Module,
        ruta_cartucho: str | Path,
        vector_latente: torch.Tensor,
        presion_relativa: float = 0.15,
        decaimiento_ventana: float = 0.0,
        max_pasadas_por_capa: int | None = None,
    ) -> "InyectorLatenteONP":
        data = torch.load(ruta_cartucho, map_location="cpu", weights_only=True)
        manifest = data.get("manifest", {})
        perfil_dict = manifest.get("perfil_capas")
        if not perfil_dict:
            raise ValueError("El cartucho no contiene 'manifest.perfil_capas' (requiere protocolo ONP-v2.0).")
        perfil = PerfilCapasONP.from_manifest(perfil_dict)
        return cls(
            modelo=modelo,
            perfil=perfil,
            vector_latente=vector_latente,
            presion_relativa=presion_relativa,
            decaimiento_ventana=decaimiento_ventana,
            max_pasadas_por_capa=max_pasadas_por_capa,
        )

    def _calcular_delta_capa(self, idx_capa: int, tensor_ref: torch.Tensor) -> torch.Tensor:
        rms_capa = self.perfil.rms_por_capa.get(idx_capa)
        if rms_capa is None:
            rms_capa = float(torch.sqrt((tensor_ref.detach().float() ** 2).mean()).item())

        span = max(1, self.perfil.capa_corte - self.perfil.capa_inicio)
        posicion_rel = max(0, idx_capa - self.perfil.capa_inicio) / span
        factor_decaimiento = max(0.0, 1.0 - self.decaimiento_ventana * posicion_rel)
        escala_capa = rms_capa * self.presion_relativa * factor_decaimiento

        dir_local = self._direccion_unitaria_rms.to(device=tensor_ref.device, dtype=torch.float32)
        if dir_local.shape[0] == 1 and tensor_ref.shape[0] > 1:
            dir_local = dir_local.expand(tensor_ref.shape[0], -1)
        elif dir_local.shape[0] != tensor_ref.shape[0]:
            dir_local = dir_local[:1].expand(tensor_ref.shape[0], -1)

        delta = dir_local * escala_capa
        if tensor_ref.ndim == 3:
            delta = delta.unsqueeze(1).expand(-1, tensor_ref.shape[1], -1)
        return delta.to(dtype=tensor_ref.dtype)

    def _crear_hook(self, idx_capa: int):
        def _hook(_modulo: nn.Module, _entrada: Any, salida: Any) -> Any:
            if not self.activo:
                return salida
            if self.max_pasadas_por_capa is not None:
                usadas = self.conteo_inyecciones.get(idx_capa, 0)
                if usadas >= self.max_pasadas_por_capa:
                    return salida

            if isinstance(salida, tuple):
                if len(salida) == 0 or not isinstance(salida[0], torch.Tensor):
                    return salida
                self.conteo_inyecciones[idx_capa] = self.conteo_inyecciones.get(idx_capa, 0) + 1
                h_mod = salida[0] + self._calcular_delta_capa(idx_capa, salida[0])
                return (h_mod, *salida[1:])

            if isinstance(salida, torch.Tensor):
                self.conteo_inyecciones[idx_capa] = self.conteo_inyecciones.get(idx_capa, 0) + 1
                return salida + self._calcular_delta_capa(idx_capa, salida)

            return salida

        return _hook

    def activar(self) -> "InyectorLatenteONP":
        if self.activo:
            return self
        _, bloques = LayerProbe.localizar_bloques_transformer(self.modelo)
        inicio = max(0, self.perfil.capa_inicio)
        fin = min(len(bloques), self.perfil.capa_corte)

        self.desactivar()
        self.capas_inyectadas = list(range(inicio, fin))
        self.conteo_inyecciones = {idx: 0 for idx in self.capas_inyectadas}
        for idx in self.capas_inyectadas:
            handle = bloques[idx].register_forward_hook(self._crear_hook(idx))
            self._hooks.append(handle)
        self.activo = True
        return self

    def desactivar(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        self.activo = False

    def __enter__(self) -> "InyectorLatenteONP":
        return self.activar()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.desactivar()
