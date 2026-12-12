import sys
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.onp_bridge import ONPBridge
from src.calibrador_cartuchos import CalibradorCartuchos
from benchmarks.calibrar_telemetria_vision import construir_dataset_telemetria, construir_dataset_vision


class ProyectorNativoQwen4(nn.Module):
    """Proyector ligero en CPU (<2 MB) adaptable a cualquier dimension latente de Qwen 4 35B."""

    def __init__(self, dim_in: int, dim_out: int, num_latents: int = 1):
        super().__init__()
        self.num_latents = num_latents
        self.dim_out = dim_out
        self.encoder = nn.Sequential(
            nn.Linear(dim_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, dim_out * num_latents),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.encoder(x)
        if self.num_latents == 1:
            return out
        return out.view(x.size(0), self.num_latents, self.dim_out)


def main() -> None:
    torch.manual_seed(42)
    bridge = ONPBridge("http://127.0.0.1:8080")
    print("=== CALIBRACION NATIVA ONP-v2 -> QWEN 4 35B (PolyStrata :8080 · 0 MB VRAM PyTorch) ===")

    if not bridge.polystrata_disponible():
        print("[ERROR] PolyStrata (:8080) esta apagado. Arranca run-qwen4-ud-q4_k_xl.bat (con --embeddings) y vuelve a ejecutar.")
        sys.exit(1)

    sonda = bridge.obtener_embedding_qwen4("sonda dimensional ONP-v2")
    if sonda is None:
        print("[ERROR] PolyStrata (:8080) esta activo pero /v1/embeddings no responde. Añade --embeddings en el .bat de llama-server.")
        sys.exit(1)

    dim_qwen4 = int(sonda.shape[-1])
    print(f"[OK] Espacio latente nativo detectado en Qwen 4 35B: dim={dim_qwen4}")

    # 1. Calibrar Telemetria nativa Qwen 4
    x_tel, txt_tel = construir_dataset_telemetria(muestras_por_clase=16)
    x_tel_flat = x_tel.reshape(x_tel.size(0), -1)
    proj_tel = ProyectorNativoQwen4(dim_in=x_tel_flat.size(1), dim_out=dim_qwen4, num_latents=1)
    cal_tel = CalibradorCartuchos(motor=None, proyector=proj_tel, device="cpu")
    met_tel = cal_tel.entrenar_cartucho_qwen4(
        bridge=bridge,
        entradas_sensor=x_tel_flat,
        textos_objetivo=txt_tel,
        epochs=260,
        lr=2e-3,
        val_ratio=0.20,
    )
    ruta_tel = cal_tel.exportar_cartucho(
        ROOT / "artifacts" / "cartucho_telemetria_qwen4_v2.pt",
        modalidad="telemetria_qwen4",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen4-35b",
    )
    print(f"[Telemetria Qwen4] Metrica: {met_tel} -> Audita: {ONPBridge.inspeccionar_cartucho(ruta_tel)}")

    # 2. Calibrar Vision nativa Qwen 4
    x_vis, txt_vis = construir_dataset_vision(muestras_por_clase=16)
    x_vis_flat = x_vis.reshape(x_vis.size(0), -1)
    proj_vis = ProyectorNativoQwen4(dim_in=x_vis_flat.size(1), dim_out=dim_qwen4, num_latents=1)
    cal_vis = CalibradorCartuchos(motor=None, proyector=proj_vis, device="cpu")
    met_vis = cal_vis.entrenar_cartucho_qwen4(
        bridge=bridge,
        entradas_sensor=x_vis_flat,
        textos_objetivo=txt_vis,
        epochs=260,
        lr=2e-3,
        val_ratio=0.20,
    )
    ruta_vis = cal_vis.exportar_cartucho(
        ROOT / "artifacts" / "cartucho_vision_qwen4_v2.pt",
        modalidad="vision_qwen4",
        protocol_version="ONP-v2.0",
        modelo_destino="qwen4-35b",
    )
    print(f"[Vision Qwen4]     Metrica: {met_vis} -> Audita: {ONPBridge.inspeccionar_cartucho(ruta_vis)}")


if __name__ == "__main__":
    main()
