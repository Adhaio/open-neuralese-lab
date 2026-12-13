import torch
from benchmarks.calibrar_onp_v3_qwen4_35b import calibrar_sustrato_qwen4
from src.sustrato_v3_mcp import SustratoVivoONPv3

class MockBridgeQwen4:
    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self._cache = {}

    def obtener_embedding_qwen4(self, texto: str):
        if texto not in self._cache:
            g = torch.Generator().manual_seed(abs(hash(texto)) % (2**31))
            self._cache[texto] = torch.randn(self.dim, generator=g)
        return self._cache[texto]

def test_calibrar_sustrato_qwen4_zero_vram_y_cohesion_interna(tmp_path):
    torch.manual_seed(101)
    num_clases, muestras, dim_in = 3, 16, 12
    acciones = ["ACC_0", "ACC_1", "ACC_2"]
    xs_list, textos = [], []
    for c in range(num_clases):
        base = torch.zeros(dim_in)
        base[c * 4 : (c + 1) * 4] = 3.0
        for _ in range(muestras):
            xs_list.append(base + 0.1 * torch.randn(dim_in))
            textos.append(f"estado_clase_{c}")
    xs = torch.stack(xs_list, dim=0)

    ruta_out = tmp_path / "sustrato_qwen4_test.pt"
    res = calibrar_sustrato_qwen4(
        nombre="TestQwen4",
        bridge=MockBridgeQwen4(dim=96),
        xs=xs,
        textos=textos,
        acciones=acciones,
        ruta_salida=ruta_out,
        epochs=90,
    )
    assert res["exact_match"] == 100.0
    cargado = SustratoVivoONPv3.cargar(ruta_out)
    out = cargado.inferir_continuo(xs[15].tolist())
    assert out["estado"] == "CONSENSO_LATENTE_VALIDO"
    assert out["accion_recomendada"] == "ACC_0"
    assert out["vram_mb"] == 0