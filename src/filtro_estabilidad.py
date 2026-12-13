from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiagnosticoAtractor:
    """Resultado de estabilidad de una trayectoria latente recurrente."""
    estable: bool
    convergido: bool
    toxico: bool
    similitud_paso: float
    rms_actual: float
    ratio_outlier_max: float
    motivo: str


@dataclass
class DiagnosticoCuencaOOD:
    """Evaluacion semantica dual (angulo centrado + ratio de energia) de pertenencia a la cuenca."""
    dentro_de_cuenca: bool
    similitud_max_ancla: float
    ratio_energia: float
    energia_subespacio: float
    entropia_atencion_norm: float
    motivo: str



class FiltroOrtogonalOutliers(nn.Module):
    """
    Filtro de estabilidad geometrica para ONP-v3.
    1. Proyecta fuera los subespacios de massive activation outliers (ej. L6 en Qwen3-14B).
    2. Aplica clipping suave por z-score para evitar picos en coordenadas aisladas.
    3. Re-escala la norma RMS a una cuenca de atraccion segura.
    4. Evalua convergencia vs colapso en bucles de pensamiento continuo.
    """

    def __init__(
        self,
        hidden_size: int,
        num_componentes_outlier: int = 8,
        z_clip: float = 4.0,
        rms_objetivo: float = 1.0,
        umbral_convergencia: float = 0.96,
        umbral_colapso_identidad: float = 0.9998,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size debe ser > 0.")
        self.hidden_size = int(hidden_size)
        self.num_componentes_outlier = max(1, min(int(num_componentes_outlier), hidden_size - 1))
        self.z_clip = float(z_clip)
        self.rms_objetivo = float(rms_objetivo)
        self.umbral_convergencia = float(umbral_convergencia)
        self.umbral_colapso_identidad = float(umbral_colapso_identidad)

        # Base ortonormal (hidden_size, k) de direcciones toxicas / outliers masivos
        self.register_buffer(
            "base_outliers",
            torch.zeros(self.hidden_size, self.num_componentes_outlier, dtype=torch.float32),
        )
        self.register_buffer("media_sesion", torch.zeros(self.hidden_size, dtype=torch.float32))
        self.register_buffer("calibrado", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def calibrar_desde_activaciones(self, activaciones: torch.Tensor) -> None:
        """
        Extrae la media comun y una base ortonormal que cubre tanto:
          1. Canales estructurales de magnitud absoluta masiva (massive activation outliers fijos).
          2. Autovectores principales de varianza anomala (outliers dinamicos).
        """
        x = activaciones.detach().float()
        if x.ndim == 3:
            x = x.reshape(-1, x.shape[-1])
        if x.ndim != 2 or x.shape[-1] != self.hidden_size:
            raise ValueError(f"Se esperaba ultima dimension {self.hidden_size}, recibido {tuple(x.shape)}.")
        if x.shape[0] < 2:
            raise ValueError("Se requieren al menos 2 muestras para calibrar el filtro ortogonal.")

        mu = x.mean(dim=0)
        x_centrado = x - mu

        k_total = self.num_componentes_outlier
        k_canales = max(1, k_total // 2)
        k_svd = k_total - k_canales

        # 1. Canales con mayor energia RMS estructural (detecta outliers constantes tipo L6)
        energia_canal = (x ** 2).mean(dim=0)
        top_canales = torch.topk(energia_canal, k=min(k_canales, self.hidden_size)).indices
        vectores_cand = []
        for idx in top_canales.tolist():
            e = torch.zeros(self.hidden_size, device=x.device, dtype=torch.float32)
            e[idx] = 1.0
            vectores_cand.append(e)

        # 2. Autovectores principales de varianza (SVD sobre activaciones centradas)
        if k_svd > 0:
            _, _, vh = torch.linalg.svd(x_centrado, full_matrices=False)
            for j in range(min(k_svd, vh.shape[0])):
                vectores_cand.append(vh[j])

        # Ortogonalizacion QR limpia para obtener base ortonormal exacta
        mat_cand = torch.stack(vectores_cand, dim=1)  # (D, m)
        q, _ = torch.linalg.qr(mat_cand, mode="reduced")
        base = torch.zeros(self.hidden_size, k_total, device=x.device, dtype=torch.float32)
        cols = min(k_total, q.shape[1])
        base[:, :cols] = q[:, :cols]

        self.media_sesion.copy_(mu.to(self.media_sesion.device))
        self.base_outliers.copy_(base.to(self.base_outliers.device))
        self.calibrado.fill_(True)

    def forward(self, vector: torch.Tensor, rms_destino: float | None = None) -> torch.Tensor:
        """
        Purga outliers y normaliza el tensor manteniendo gradientes limpios para entrenamientos ligeros.
        Soporta formas (D,), (B, D) o (B, S, D).
        """
        dtype_orig = vector.dtype
        v = vector.float()
        squeeze_1d = v.ndim == 1
        if squeeze_1d:
            v = v.unsqueeze(0)

        if bool(self.calibrado.item()):
            v = v - self.media_sesion
            # Proyeccion ortogonal: v_limpio = v - (v @ U) @ U^T
            coords_outlier = torch.matmul(v, self.base_outliers)
            v = v - torch.matmul(coords_outlier, self.base_outliers.T)

        # Clipping suave por z-score para frenar picos aislados
        rms_pre = torch.sqrt((v ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        limite = self.z_clip * rms_pre
        v = torch.clamp(v, min=-limite, max=limite)

        # Normalizacion RMS controlada hacia cuenca de atraccion segura
        objetivo = float(rms_destino) if rms_destino is not None else self.rms_objetivo
        rms_post = torch.sqrt((v ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-8)
        v_norm = (v / rms_post) * objetivo

        if squeeze_1d:
            v_norm = v_norm.squeeze(0)
        return v_norm.to(dtype=dtype_orig)

    @torch.no_grad()
    def evaluar_estabilidad_atractor(
        self,
        h_anterior: torch.Tensor,
        h_actual: torch.Tensor,
        rms_referencia: float | None = None,
    ) -> DiagnosticoAtractor:
        """
        Detecta si un ciclo recurrente convergio a un atractor sano o cayo en un pozo degenerado.
        """
        a = h_anterior.detach().float().reshape(-1, self.hidden_size)
        b = h_actual.detach().float().reshape(-1, self.hidden_size)

        if torch.isnan(b).any() or torch.isinf(b).any():
            return DiagnosticoAtractor(
                estable=False,
                convergido=False,
                toxico=True,
                similitud_paso=0.0,
                rms_actual=float("nan"),
                ratio_outlier_max=float("inf"),
                motivo="Colapso numerico (NaN/Inf detectado en estado latente).",
            )

        sim = float(F.cosine_similarity(a, b, dim=-1).mean().item())
        rms_act = float(torch.sqrt((b ** 2).mean()).item())
        max_abs = float(b.abs().max().item())
        ratio_outlier = max_abs / max(rms_act, 1e-8)

        ref = float(rms_referencia) if rms_referencia is not None else self.rms_objetivo
        deriva_rms = abs(rms_act - ref) / max(ref, 1e-8)

        if deriva_rms > 2.5 or ratio_outlier > (self.z_clip * 3.0):
            return DiagnosticoAtractor(
                estable=False,
                convergido=False,
                toxico=True,
                similitud_paso=round(sim, 6),
                rms_actual=round(rms_act, 6),
                ratio_outlier_max=round(ratio_outlier, 4),
                motivo="Explosion de norma RMS o pico outlier fuera de cuenca segura.",
            )

        if sim >= self.umbral_colapso_identidad:
            return DiagnosticoAtractor(
                estable=False,
                convergido=True,
                toxico=True,
                similitud_paso=round(sim, 6),
                rms_actual=round(rms_act, 6),
                ratio_outlier_max=round(ratio_outlier, 4),
                motivo="Atractor degenerado (estancamiento/bucle repetitivo casi identico).",
            )

        if sim < 0.20:
            return DiagnosticoAtractor(
                estable=False,
                convergido=False,
                toxico=True,
                similitud_paso=round(sim, 6),
                rms_actual=round(rms_act, 6),
                ratio_outlier_max=round(ratio_outlier, 4),
                motivo="Oscilacion caotica entre pasos consecutivos.",
            )

        convergido = sim >= self.umbral_convergencia
        return DiagnosticoAtractor(
            estable=True,
            convergido=convergido,
            toxico=False,
            similitud_paso=round(sim, 6),
            rms_actual=round(rms_act, 6),
            ratio_outlier_max=round(ratio_outlier, 4),
            motivo="Trayectoria convergente en cuenca sana." if convergido else "Trayectoria en transicion activa.",
        )

    @torch.no_grad()
    def evaluar_confianza_cuenca(
        self,
        vector_consulta: torch.Tensor,
        anclas_conocidas: torch.Tensor,
        pesos_atencion: torch.Tensor | None = None,
        umbral_similitud_min: float = 0.25,
        umbral_entropia_max: float = 0.96,
        umbral_energia_min: float = 0.20,
        umbral_energia_max: float = 3.00,
    ) -> DiagnosticoCuencaOOD:
        """
        Doble filtro OOD:
          1. Direccion angular en el espacio centrado respecto a mu_anclas.
          2. Ratio de energia centrada (||v - mu|| / mean(||anclas - mu||)) para bloquear tanto
             vectores colapsados al origen (evitando inestabilidad 0/0) como outliers desbocados.
        """
        v = vector_consulta.detach().float().reshape(-1, self.hidden_size)
        anclas = anclas_conocidas.detach().float().reshape(-1, self.hidden_size).to(v.device)

        if anclas.shape[0] == 0:
            return DiagnosticoCuencaOOD(
                dentro_de_cuenca=False,
                similitud_max_ancla=0.0,
                ratio_energia=0.0,
                energia_subespacio=0.0,
                entropia_atencion_norm=1.0,
                motivo="Banco de anclas vacio: sin respaldo semantico.",
            )

        if anclas.shape[0] >= 2:
            centroide = anclas.mean(dim=0, keepdim=True)
            v_centrado = v - centroide
            a_centrado = anclas - centroide
        else:
            v_centrado = v
            a_centrado = anclas

        norma_v = torch.linalg.norm(v_centrado, dim=-1)
        norma_a_media = torch.linalg.norm(a_centrado, dim=-1).mean().clamp_min(1e-8)
        ratio_energia = float((norma_v / norma_a_media).mean().item())

        # Bloqueo inmediato por energia colapsada o desbordada (antes de dividir en normalize)
        if ratio_energia < umbral_energia_min:
            return DiagnosticoCuencaOOD(
                dentro_de_cuenca=False,
                similitud_max_ancla=0.0,
                ratio_energia=round(ratio_energia, 6),
                energia_subespacio=0.0,
                entropia_atencion_norm=1.0,
                motivo=f"Colapso de energia centrada ({ratio_energia:.3f} < {umbral_energia_min}): vector sin senal.",
            )

        if ratio_energia > umbral_energia_max:
            return DiagnosticoCuencaOOD(
                dentro_de_cuenca=False,
                similitud_max_ancla=0.0,
                ratio_energia=round(ratio_energia, 6),
                energia_subespacio=0.0,
                entropia_atencion_norm=1.0,
                motivo=f"Desbordamiento de energia centrada ({ratio_energia:.3f} > {umbral_energia_max}): outlier OOD.",
            )

        v_norm = F.normalize(v_centrado, dim=-1)
        a_norm = F.normalize(a_centrado, dim=-1)

        sims = torch.matmul(v_norm, a_norm.T)
        sim_max = float(sims.max(dim=-1).values.mean().item())

        q_sub, _ = torch.linalg.qr(a_norm.T, mode="reduced")
        proy = torch.matmul(torch.matmul(v_norm, q_sub), q_sub.T)
        energia_sub = float((proy ** 2).sum(dim=-1).mean().item())

        entropia_norm = 0.0
        if pesos_atencion is not None and pesos_atencion.numel() > 1:
            p = pesos_atencion.detach().float().reshape(-1, pesos_atencion.shape[-1]).clamp_min(1e-8)
            p = p / p.sum(dim=-1, keepdim=True)
            m = p.shape[-1]
            ent = -(p * torch.log(p)).sum(dim=-1)
            ent_max = float(torch.log(torch.tensor(float(m), device=p.device)).item())
            entropia_norm = float((ent / max(ent_max, 1e-8)).mean().item())

        if sim_max < umbral_similitud_min:
            return DiagnosticoCuencaOOD(
                dentro_de_cuenca=False,
                similitud_max_ancla=round(sim_max, 6),
                ratio_energia=round(ratio_energia, 6),
                energia_subespacio=round(energia_sub, 6),
                entropia_atencion_norm=round(entropia_norm, 6),
                motivo=f"Vector fuera de cuenca angular (sim_max={sim_max:.3f} < {umbral_similitud_min}).",
            )

        if pesos_atencion is not None and pesos_atencion.numel() > 1 and entropia_norm > umbral_entropia_max:
            return DiagnosticoCuencaOOD(
                dentro_de_cuenca=False,
                similitud_max_ancla=round(sim_max, 6),
                ratio_energia=round(ratio_energia, 6),
                energia_subespacio=round(energia_sub, 6),
                entropia_atencion_norm=round(entropia_norm, 6),
                motivo=f"Entropia de atencion difusa/OOD ({entropia_norm:.3f} > {umbral_entropia_max}).",
            )

        return DiagnosticoCuencaOOD(
            dentro_de_cuenca=True,
            similitud_max_ancla=round(sim_max, 6),
            ratio_energia=round(ratio_energia, 6),
            energia_subespacio=round(energia_sub, 6),
            entropia_atencion_norm=round(entropia_norm, 6),
            motivo="Vector respaldado por cuenca semantica y energia valida.",
        )
