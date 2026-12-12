from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layer_probe import LayerProbe, InyectorLatenteONP, PerfilCapasONP
from src.calibrador_cartuchos import CalibradorCartuchos
from src.onp_bridge import ONPBridge

class _BloqueToyRecurrente(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor):
        return (self.proj(x), None)

class _ModeloToyRecurrente(nn.Module):
    """Simula un modelo recurrente estilo Huginn (4 bloques core_block ejecutados en bucle)."""

    def __init__(self, num_capas: int = 4, hidden_size: int = 32, num_steps: int = 6):
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)
        self.core_block = nn.ModuleList([_BloqueToyRecurrente(hidden_size) for _ in range(num_capas)])
        self.head = nn.Linear(hidden_size, 64, bias=False)
        self.num_steps = num_steps

    def forward(self, input_ids: torch.Tensor, num_steps: int | None = None):
        pasos = num_steps or self.num_steps
        h = self.embed(input_ids)
        for _ in range(pasos):
            for bloque in self.core_block:
                h = bloque(h)[0]
        return self.head(h)

class _MotorToyWrapper:
    def __init__(self, modelo: nn.Module):
        self.model = modelo
        self.device = "cpu"
        self.tokenizer = self._tok

    @staticmethod
    def _tok(texto: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 128):
        ids = [((ord(c) + i) % 63) + 1 for i, c in enumerate(texto[:12])] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

def test_layer_probe_no_pisa_capa_cero_cuando_inicio_ratio_positivo():
    modelo = _ModeloToyRecurrente(num_capas=4, hidden_size=32, num_steps=4)
    perfil = LayerProbe.sondar_modelo(
        modelo,
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        inicio_ratio=0.12,
        corte_ratio=0.75,
    )
    # Aunque round(4 * 0.12) == 0, inicio_ratio > 0 debe respetar capa_inicio >= 1
    assert perfil.capa_inicio >= 1
    assert perfil.capa_corte > perfil.capa_inicio

def test_inyector_limita_pasadas_en_modelos_recurrentes():
    torch.manual_seed(11)
    modelo = _ModeloToyRecurrente(num_capas=4, hidden_size=32, num_steps=6)
    modelo.eval()
    entrada = {"input_ids": torch.tensor([[2, 5, 9, 12]])}
    perfil = LayerProbe.sondar_modelo(modelo, entrada, inicio_ratio=0.25, corte_ratio=0.75)

    vec = torch.randn(32)
    with torch.no_grad():
        with InyectorLatenteONP(modelo, perfil, vec, presion_relativa=0.20, max_pasadas_por_capa=1) as iny_1:
            out_1 = modelo(**entrada)
            assert iny_1.conteo_inyecciones[perfil.capa_inicio] == 1

        with InyectorLatenteONP(modelo, perfil, vec, presion_relativa=0.20, max_pasadas_por_capa=None) as iny_all:
            out_all = modelo(**entrada)
            assert iny_all.conteo_inyecciones[perfil.capa_inicio] == 6

    assert not torch.allclose(out_1, out_all)

def test_calibracion_deep_target_y_autonegociacion_manifest_onp_v2(tmp_path: Path):
    torch.manual_seed(21)
    modelo = _ModeloToyRecurrente(num_capas=4, hidden_size=32, num_steps=3)
    modelo.eval()
    motor = _MotorToyWrapper(modelo)

    perfil = LayerProbe.sondar_modelo(
        modelo,
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        inicio_ratio=0.25,
        corte_ratio=0.75,
        presion_relativa=0.20,
    )

    proyector = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 32))
    etiquetas = ["ALERTA_OOM", "REPOSO_OK", "CARGA_BF16", "THROTTLING"]
    xs, textos = [], []
    for idx, et in enumerate(etiquetas):
        patron = torch.zeros(6)
        patron[idx] = 4.0
        for _ in range(5):
            xs.append(patron + 0.05 * torch.randn(6))
            textos.append(et)

    cal = CalibradorCartuchos(motor=motor, proyector=proyector, device="cpu")
    metrica = cal.entrenar_cartucho_profundo(
        entradas_sensor=torch.stack(xs, dim=0),
        textos_objetivo=textos,
        perfil=perfil,
        epochs=160,
        lr=3e-3,
        val_ratio=0.25,
    )
    assert metrica["alineacion_val"] >= 0.75
    assert metrica["certificado_onp"] is True
    assert metrica["capa_objetivo"] == perfil.capa_inicio

    ruta_pt = cal.exportar_cartucho(
        tmp_path / "cartucho_deep_v2.pt",
        modalidad="telemetria_deep_v2",
        protocol_version="ONP-v2.0",
        perfil=perfil,
    )
    info = ONPBridge.inspeccionar_cartucho(ruta_pt)
    assert info["protocol_version"] == "ONP-v2.0"
    assert info["certificado_onp"] is True
    assert info["manifest"]["perfil_capas"]["capa_inicio"] == perfil.capa_inicio

    # Autonegociacion directa desde el cartucho .pt sin volver a sondear
    with InyectorLatenteONP.desde_cartucho(modelo, ruta_pt, torch.randn(32)) as iny_auto:
        assert iny_auto.activo is True
        assert iny_auto.perfil.capa_inicio == perfil.capa_inicio
        assert iny_auto.perfil.capa_corte == perfil.capa_corte
