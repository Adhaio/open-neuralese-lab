import torch
import torch.nn as nn
import torch.nn.functional as F

from src.filtro_estabilidad import FiltroOrtogonalOutliers


class PuenteAlineacionHeterogenea(nn.Module):
    """
    Interprete geometrico ligero entre dos modelos de distinta dimension (ONP-v3).
    Mapea estados ocultos del espacio emisor (d_emisor) al espacio receptor (d_receptor)
    y purga outliers en destino antes de inyectar en el flujo del receptor.
    """

    def __init__(
        self,
        dim_emisor: int,
        dim_receptor: int,
        bottleneck_dim: int = 256,
        rms_destino: float = 1.0,
        num_componentes_outlier: int = 8,
    ) -> None:
        super().__init__()
        if dim_emisor <= 0 or dim_receptor <= 0:
            raise ValueError("dim_emisor y dim_receptor deben ser > 0.")
        self.dim_emisor = int(dim_emisor)
        self.dim_receptor = int(dim_receptor)
        self.bottleneck_dim = max(16, min(int(bottleneck_dim), min(self.dim_emisor, self.dim_receptor)))
        self.rms_destino = float(rms_destino)

        self.proj_directa = nn.Linear(self.dim_emisor, self.dim_receptor, bias=False)
        self.encoder = nn.Linear(self.dim_emisor, self.bottleneck_dim, bias=False)
        self.decoder = nn.Linear(self.bottleneck_dim, self.dim_receptor, bias=False)
        self.norm_puente = nn.LayerNorm(self.bottleneck_dim)

        self.filtro_destino = FiltroOrtogonalOutliers(
            hidden_size=self.dim_receptor,
            num_componentes_outlier=num_componentes_outlier,
            rms_objetivo=self.rms_destino,
        )

    def forward(self, estado_emisor: torch.Tensor, rms_objetivo: float | None = None) -> torch.Tensor:
        dtype_orig = estado_emisor.dtype
        x = estado_emisor.float()
        z = F.silu(self.norm_puente(self.encoder(x)))
        y = self.proj_directa(x) + 0.25 * self.decoder(z)
        objetivo = float(rms_objetivo) if rms_objetivo is not None else self.rms_destino
        y_limpio = self.filtro_destino(y, rms_destino=objetivo)
        return y_limpio.to(dtype=dtype_orig)

    def calibrar_pares(
        self,
        estados_emisor: torch.Tensor,
        estados_receptor: torch.Tensor,
        pasos: int = 80,
        lr: float = 1e-2,
    ) -> float:
        x = estados_emisor.detach().float()
        target = estados_receptor.detach().float()
        if x.ndim != 2 or x.shape[-1] != self.dim_emisor:
            raise ValueError(f"estados_emisor debe ser (N, {self.dim_emisor}).")
        if target.ndim != 2 or target.shape[-1] != self.dim_receptor or target.shape[0] != x.shape[0]:
            raise ValueError(f"estados_receptor debe ser ({x.shape[0]}, {self.dim_receptor}).")

        target_norm = F.normalize(target, dim=-1)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)

        self.train()
        for _ in range(max(1, int(pasos))):
            opt.zero_grad()
            pred = self.forward(x)
            pred_norm = F.normalize(pred.float(), dim=-1)
            loss_cos = 1.0 - F.cosine_similarity(pred_norm, target_norm, dim=-1).mean()
            loss_mse = F.mse_loss(pred.float(), target)
            loss = loss_cos + 0.1 * loss_mse
            loss.backward()
            opt.step()

        self.eval()
        with torch.no_grad():
            pred_final = F.normalize(self.forward(x).float(), dim=-1)
            sim_final = float(F.cosine_similarity(pred_final, target_norm, dim=-1).mean().item())
        return round(sim_final, 6)
