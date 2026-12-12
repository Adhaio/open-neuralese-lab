from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from src.calibrador_cartuchos import CalibradorCartuchos
from src.onp_bridge import ONPBridge


class _BridgeMockQwen4:
    """Simula ONPBridge conectado a Qwen 4 35B (:8080) con espacio latente nativo de dim=64."""

    def __init__(self, dim: int = 64, disponible: bool = True):
        self.dim = dim
        self.disponible = disponible
        torch.manual_seed(123)
        self._tabla: dict[str, torch.Tensor] = {}

    def polystrata_disponible(self, timeout: float = 1.0) -> bool:
        return self.disponible

    def obtener_embedding_qwen4(self, texto: str, timeout: float = 5.0) -> torch.Tensor | None:
        if not self.disponible:
            return None
        if texto not in self._tabla:
            g = torch.Generator().manual_seed(abs(hash(texto)) % (2**31))
            v = torch.randn(self.dim, generator=g)
            self._tabla[texto] = F.normalize(v, dim=-1)
        return self._tabla[texto]


class _ProyectorLigeroCPU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 128),
            nn.GELU(),
            nn.Linear(128, dim_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_calibrar_cartucho_nativo_qwen4_certificado_onp_v2(tmp_path: Path):
    torch.manual_seed(42)
    bridge = _BridgeMockQwen4(dim=64, disponible=True)
    proyector = _ProyectorLigeroCPU(dim_in=8, dim_out=64)

    # 4 clases separables -> debe superar >= 0.75 en validacion y certificarse como ONP-v2.0
    etiquetas_clase = [
        "ESTADO_REPOSO_GPU",
        "CARGA_ALTA_TENSOR",
        "ALERTA_TEMPERATURA",
        "RECUPERACION_SISTEMA",
    ]
    xs, textos = [], []
    for c_idx, txt in enumerate(etiquetas_clase):
        base = torch.zeros(8)
        base[c_idx * 2 : c_idx * 2 + 2] = 3.0
        for _ in range(6):
            xs.append(base + 0.05 * torch.randn(8))
            textos.append(txt)

    entradas = torch.stack(xs, dim=0)
    calibrador = CalibradorCartuchos(motor=None, proyector=proyector, device="cpu")
    metrica = calibrador.entrenar_cartucho_qwen4(
        bridge=bridge,
        entradas_sensor=entradas,
        textos_objetivo=textos,
        epochs=180,
        lr=3e-3,
        val_ratio=0.25,
    )

    assert metrica["alineacion_val"] >= 0.75
    assert metrica["certificado_onp"] is True
    assert metrica["dim_objetivo"] == 64

    ruta_cartucho = calibrador.exportar_cartucho(
        tmp_path / "cartucho_qwen4_v2.pt",
        modalidad="telemetria_qwen4",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen4-35b",
    )
    inspeccion = ONPBridge.inspeccionar_cartucho(ruta_cartucho)
    assert inspeccion["protocol_version"] == "ONP-v2.0"
    assert inspeccion["certificado_onp"] is True
    assert inspeccion["modo_operacion"] == "INYECCION_LATENTE_DIRECTA"


def test_calibrar_cartucho_nativo_qwen4_rechaza_ruido_bajo_umbral(tmp_path: Path):
    torch.manual_seed(99)
    bridge = _BridgeMockQwen4(dim=64, disponible=True)
    proyector = _ProyectorLigeroCPU(dim_in=8, dim_out=64)

    # Entradas puramente aleatorias sin correlacion con los textos -> no debe certificarse
    entradas = torch.randn(20, 8)
    textos = [f"estado_aleatorio_unico_{i}" for i in range(20)]

    calibrador = CalibradorCartuchos(motor=None, proyector=proyector, device="cpu")
    metrica = calibrador.entrenar_cartucho_qwen4(
        bridge=bridge,
        entradas_sensor=entradas,
        textos_objetivo=textos,
        epochs=30,
        lr=1e-3,
        val_ratio=0.25,
    )

    assert metrica["alineacion_val"] < 0.75
    assert metrica["certificado_onp"] is False

    ruta_cartucho = calibrador.exportar_cartucho(
        tmp_path / "cartucho_ruido_v2.pt",
        modalidad="ruido_test",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen4-35b",
    )
    inspeccion = ONPBridge.inspeccionar_cartucho(ruta_cartucho)
    assert inspeccion["certificado_onp"] is False
    assert inspeccion["modo_operacion"] == "FALLBACK_SEGURO_TEXTO"


def test_calibrar_cartucho_qwen4_falla_limpio_si_polystrata_apagado():
    bridge = _BridgeMockQwen4(dim=64, disponible=False)
    proyector = _ProyectorLigeroCPU(dim_in=8, dim_out=64)
    calibrador = CalibradorCartuchos(motor=None, proyector=proyector, device="cpu")

    with pytest.raises(ConnectionError, match="PolyStrata"):
        calibrador.entrenar_cartucho_qwen4(
            bridge=bridge,
            entradas_sensor=torch.randn(4, 8),
            textos_objetivo=["a", "b", "c", "d"],
        )
