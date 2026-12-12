import time
import torch
from src.sync_memoria import sincronizar_memoria_incremental


class MotorMockIncremental:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.perfil_hw = {"dtype_banco": torch.bfloat16}
        self.llamadas = 0
        self.textos_codificados = []

    def pensar_lote_latente(self, textos: list[str], num_steps=None) -> torch.Tensor:
        self.llamadas += 1
        self.textos_codificados.extend(textos)
        return torch.ones((len(textos), self.dim), dtype=torch.bfloat16) * self.llamadas


def test_sincronizacion_incremental_mtime(tmp_path):
    repo = tmp_path / "repo_demo"
    repo.mkdir()
    f1 = repo / "alpha.py"
    f2 = repo / "beta.py"
    f1.write_text("def func_a():\n    return 1\n", encoding="utf-8")
    f2.write_text("def func_b():\n    return 2\n", encoding="utf-8")

    memoria_pt = tmp_path / "artifacts" / "memoria_viva.pt"
    motor = MotorMockIncremental(dim=32)

    # 1. Primera pasada: indexa ambos archivos
    r1 = sincronizar_memoria_incremental(motor, repo, memoria_pt)
    assert r1["stats"] == {"reutilizados": 0, "actualizados": 2, "eliminados": 0}
    assert len(r1["docs"]) == 2
    assert r1["banco"].shape == (2, 32)

    # 2. Segunda pasada sin cambios: 0 llamadas al motor
    motor.llamadas = 0
    r2 = sincronizar_memoria_incremental(motor, repo, memoria_pt)
    assert r2["stats"] == {"reutilizados": 2, "actualizados": 0, "eliminados": 0}
    assert r2["hubo_cambios"] is False
    assert motor.llamadas == 0

    # 3. Modificamos solo beta.py y forzamos avance de mtime
    time.sleep(0.02)
    f2.write_text("def func_b():\n    return 99\n\ndef func_c():\n    return 100\n", encoding="utf-8")

    r3 = sincronizar_memoria_incremental(motor, repo, memoria_pt)
    assert r3["stats"] == {"reutilizados": 1, "actualizados": 1, "eliminados": 0}
    assert motor.llamadas == 1
    assert len(r3["docs"]) == 3

    # 4. Verificamos carga estricta weights_only=True (Modo Mapa Dormido)
    crudo = torch.load(memoria_pt, map_location="cpu", weights_only=True)
    assert crudo["protocol_version"] == "ONP-v1.0"
    assert "docs" in crudo and "banco" in crudo
