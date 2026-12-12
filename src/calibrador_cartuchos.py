from datetime import datetime, timezone
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

class CalibradorCartuchos:
    """Alinea proyectores ligeros (Vision, Telemetria, Audio) con el espacio latente de Huginn mediante perdida hibrida InfoNCE + Coseno Directo."""

    def __init__(self, motor, proyector: nn.Module):
        self.motor = motor
        self.device = motor.device
        self.proyector = proyector.to(self.device)
        self.ultima_metrica: dict = {}

    def entrenar_cartucho(
        self,
        entradas_sensor: torch.Tensor,
        textos_objetivo: list[str],
        epochs: int = 180,
        lr: float = 2e-3,
        temperatura: float = 0.07,
        peso_coseno: float = 2.0,
        val_ratio: float = 0.0,
    ) -> dict:
        """
        Entrena solo el cartucho sin tocar ni un peso de Huginn.
        Combina InfoNCE (separacion contrastiva) + Alineacion Coseno Directa (>0.75) + CosineAnnealingLR.
        """
        self.proyector.train()
        with torch.no_grad():
            objetivos = self.motor.pensar_lote_latente(textos_objetivo, num_steps=6)[:, :5280]
            objetivos = F.normalize(objetivos.to(self.device).float(), dim=-1)

        x = entradas_sensor.to(self.device).float()
        n_total = x.size(0)

        # Split opcional train/val cuando el dataset es amplio (>= 10 muestras y val_ratio > 0)
        usar_val = val_ratio > 0.0 and n_total >= 10
        if usar_val:
            n_val = max(2, int(n_total * val_ratio))
            perm = torch.randperm(n_total, device=self.device)
            idx_val, idx_train = perm[:n_val], perm[n_val:]
            x_train, obj_train = x[idx_train], objetivos[idx_train]
            x_val, obj_val = x[idx_val], objetivos[idx_val]
        else:
            x_train, obj_train = x, objetivos
            x_val, obj_val = x, objetivos

        opt = torch.optim.AdamW(self.proyector.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
        etiquetas = torch.arange(x_train.size(0), device=self.device)

        loss_final = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            pred = F.normalize(self.proyector(x_train), dim=-1)

            # 1. Perdida contrastiva simetrica (evita colapso modal)
            logits = (pred @ obj_train.T) / temperatura
            loss_infonce = 0.5 * (F.cross_entropy(logits, etiquetas) + F.cross_entropy(logits.T, etiquetas))

            # 2. Alineacion coseno directa (empuja el angulo exacto > 0.75)
            loss_cos = (1.0 - (pred * obj_train).sum(dim=-1)).mean()

            loss = loss_infonce + peso_coseno * loss_cos
            loss.backward()
            opt.step()
            scheduler.step()
            loss_final = float(loss.item())

        self.proyector.eval()
        with torch.no_grad():
            sim_train = (F.normalize(self.proyector(x_train), dim=-1) * obj_train).sum(dim=-1).mean().item()
            sim_val = (F.normalize(self.proyector(x_val), dim=-1) * obj_val).sum(dim=-1).mean().item()

        self.ultima_metrica = {
            "loss_final": round(loss_final, 5),
            "alineacion_coseno": round(float(sim_val), 4),
            "alineacion_train": round(float(sim_train), 4),
            "alineacion_val": round(float(sim_val), 4),
            "muestras": n_total,
            "certificado_onp": bool(sim_val >= 0.75),
        }
        return self.ultima_metrica

    def exportar_cartucho(self, ruta: str | Path, modalidad: str) -> Path:
        p = Path(ruta)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "protocol_version": "ONP-v1.0",
            "protocolo": "ONP-Cartridge-v1",
            "modalidad": modalidad,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "alineacion_coseno": self.ultima_metrica.get("alineacion_coseno", 0.0),
            "certificado_onp": self.ultima_metrica.get("certificado_onp", False),
            "manifest": {
                "preferred_families": ["huginn-3.5b", "qwen4-35b", "qwen3"],
                "dim_huginn": 5280,
                "dtype": "float16",
            },
            "state_dict": {k: v.detach().cpu().half() for k, v in self.proyector.state_dict().items()},
        }, p)
        return p

    def cargar_cartucho(self, ruta: str | Path) -> dict:
        data = torch.load(ruta, map_location=self.device, weights_only=True)
        self.proyector.load_state_dict({k: v.float().to(self.device) for k, v in data["state_dict"].items()})
        self.proyector.eval()
        return data
