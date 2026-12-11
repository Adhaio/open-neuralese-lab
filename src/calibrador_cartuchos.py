from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

class CalibradorCartuchos:
    """Alinea proyectores ligeros (Vision, Telemetria, Audio) con el espacio latente de Huginn mediante perdida contrastiva."""

    def __init__(self, motor, proyector: nn.Module):
        self.motor = motor
        self.device = motor.device
        self.proyector = proyector.to(self.device)

    def entrenar_cartucho(
        self,
        entradas_sensor: torch.Tensor,
        textos_objetivo: list[str],
        epochs: int = 120,
        lr: float = 1e-3,
        temperatura: float = 0.07,
    ) -> dict:
        """Entrena solo el cartucho (~400 KB) sin tocar ni un peso de Huginn."""
        self.proyector.train()
        # 1. Extraemos los vectores objetivo del espacio latente de Huginn (congelado)
        with torch.no_grad():
            objetivos = self.motor.pensar_lote_latente(textos_objetivo, num_steps=6)[:, :5280]
            objetivos = F.normalize(objetivos, dim=-1)

        x = entradas_sensor.to(self.device).float()
        opt = torch.optim.AdamW(self.proyector.parameters(), lr=lr, weight_decay=1e-2)
        etiquetas = torch.arange(x.size(0), device=self.device)

        loss_final = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            pred = F.normalize(self.proyector(x), dim=-1)
            logits = (pred @ objetivos.T) / temperatura
            loss = 0.5 * (F.cross_entropy(logits, etiquetas) + F.cross_entropy(logits.T, etiquetas))
            loss.backward()
            opt.step()
            loss_final = float(loss.item())

        self.proyector.eval()
        with torch.no_grad():
            sim_diag = (F.normalize(self.proyector(x), dim=-1) * objetivos).sum(dim=-1).mean().item()

        return {
            "loss_final": round(loss_final, 5),
            "alineacion_coseno": round(float(sim_diag), 4),
            "muestras": x.size(0),
        }

    def exportar_cartucho(self, ruta: str | Path, modalidad: str) -> Path:
        p = Path(ruta)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "protocolo": "ONP-Cartridge-v1",
            "modalidad": modalidad,
            "state_dict": {k: v.detach().cpu().half() for k, v in self.proyector.state_dict().items()},
        }, p)
        return p

    def cargar_cartucho(self, ruta: str | Path) -> dict:
        data = torch.load(ruta, map_location=self.device, weights_only=True)
        self.proyector.load_state_dict({k: v.float().to(self.device) for k, v in data["state_dict"].items()})
        self.proyector.eval()
        return data
