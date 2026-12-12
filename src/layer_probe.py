from dataclasses import dataclass, asdict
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

class LayerProbe:
    """
    Escaner agnostico de profundidad relativa y geometria RMS (ONP-v2).
    Descubre automaticamente los bloques Transformer, mapea depth_ratio -> indice de capa
    y mide la norma RMS real del residual stream para calibrar inyecciones sin hardcodear capas.
    """

    @staticmethod
    def localizar_bloques_transformer(modelo: nn.Module) -> tuple[str, nn.ModuleList]:
        """Localiza la ModuleList principal de capas del Transformer en cualquier arquitectura HF/PyTorch."""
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

        # Busqueda generica: la ModuleList mas larga dentro del modelo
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
        """
        Ejecuta una pasada limpia con forward hooks para medir la norma RMS real del residual stream
        y calcular los indices de capa por profundidad relativa (sin hardcodear L3).
        """
        modelo.eval()
        ruta_bloques, bloques = cls.localizar_bloques_transformer(modelo)
        total_capas = len(bloques)
        hidden_size = cls.inferir_hidden_size(modelo)

        capa_inicio = max(0, min(total_capas - 1, round(total_capas * inicio_ratio)))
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
        """
        Reescala un vector latente para que su norma RMS coincida exactamente con la presion
        geometrica segura de la capa_inicio descubierta para ese modelo.
        """
        v = vector.float()
        rms_actual = torch.sqrt((v ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        return (v / rms_actual) * perfil.escala_inyeccion_recomendada
