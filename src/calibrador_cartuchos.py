from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.layer_probe import LayerProbe, PerfilCapasONP

class CalibradorCartuchos:
    """
    Alinea proyectores ligeros (Vision, Telemetria, Audio) con el espacio latente nativo
    de Huginn (Capa 0 o Deep-Target ONP-v2) o directamente contra Qwen 4 35B via ONPBridge (0 MB VRAM).
    """

    def __init__(self, motor: Any | None, proyector: nn.Module, device: str | None = None):
        self.motor = motor
        self.device = device or (getattr(motor, "device", None) if motor is not None else "cpu")
        self.proyector = proyector.to(self.device)
        self.ultima_metrica: dict = {}

    @torch.no_grad()
    def _extraer_objetivos_capa0(self, textos_objetivo: list[str], num_latents: int = 1) -> tuple[torch.Tensor, float]:
        if self.motor is None:
            raise ValueError("Se requiere un motor PyTorch para extraer objetivos de Capa 0; usa entrenar_cartucho_qwen4 para calibracion remota.")

        modelo = getattr(self.motor, "model", None)
        tokenizer = getattr(self.motor, "tokenizer", None)
        if isinstance(modelo, nn.Module) and tokenizer is not None and hasattr(modelo, "get_input_embeddings"):
            embed_layer = modelo.get_input_embeddings()
            vecs = []
            normas = []
            for txt in textos_objetivo:
                ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(self.device)
                e = embed_layer(ids).float().squeeze(0)
                normas.append(float(e.norm(dim=-1).mean().item()))
                if num_latents == 1:
                    vecs.append(e.mean(dim=0))
                else:
                    indices = torch.linspace(0, e.size(0), steps=num_latents + 1).long()
                    slots = []
                    for k in range(num_latents):
                        ini, fin = int(indices[k].item()), max(int(indices[k].item()) + 1, int(indices[k + 1].item()))
                        slots.append(e[ini:fin].mean(dim=0))
                    vecs.append(torch.stack(slots, dim=0))
            objetivos = torch.stack(vecs, dim=0)
            escala_nativa = sum(normas) / max(1, len(normas))
            return F.normalize(objetivos, dim=-1), escala_nativa

        objetivos = self.motor.pensar_lote_latente(textos_objetivo, num_steps=6)[:, :5280].to(self.device).float()
        if num_latents > 1:
            objetivos = objetivos.unsqueeze(1).expand(-1, num_latents, -1)
        return F.normalize(objetivos, dim=-1), 1.0

    @torch.no_grad()
    def _extraer_objetivos_capa_intermedia(
        self,
        textos_objetivo: list[str],
        perfil: PerfilCapasONP,
        num_latents: int = 1,
    ) -> tuple[torch.Tensor, float]:
        """Extrae activaciones reales en perfil.capa_inicio mediante forward hook limpio."""
        if self.motor is None:
            raise ValueError("Se requiere un motor PyTorch para calibracion Deep-Target local.")
        modelo = self.motor.model
        tokenizer = self.motor.tokenizer
        modelo.eval()
        _, bloques = LayerProbe.localizar_bloques_transformer(modelo)
        bloque_objetivo = bloques[perfil.capa_inicio]

        captura: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            if "h" not in captura:
                t = out[0] if isinstance(out, tuple) else out
                captura["h"] = t.detach().float()

        handle = bloque_objetivo.register_forward_hook(_hook)
        vecs, normas = [], []
        try:
            for txt in textos_objetivo:
                captura.clear()
                ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(self.device)
                modelo(input_ids=ids)
                h = captura["h"].squeeze(0)
                normas.append(float(h.norm(dim=-1).mean().item()))
                if num_latents == 1:
                    vecs.append(h.mean(dim=0))
                else:
                    indices = torch.linspace(0, h.size(0), steps=num_latents + 1).long()
                    slots = []
                    for k in range(num_latents):
                        ini, fin = int(indices[k].item()), max(int(indices[k].item()) + 1, int(indices[k + 1].item()))
                        slots.append(h[ini:fin].mean(dim=0))
                    vecs.append(torch.stack(slots, dim=0))
        finally:
            handle.remove()

        objetivos = torch.stack(vecs, dim=0)
        escala_nativa = sum(normas) / max(1, len(normas))
        return F.normalize(objetivos, dim=-1), escala_nativa
    def _optimizar_proyector(
        self,
        entradas_sensor: torch.Tensor,
        objetivos: torch.Tensor,
        escala_nativa: float,
        epochs: int = 240,
        lr: float = 2e-3,
        temperatura: float = 0.07,
        peso_coseno: float = 2.5,
        val_ratio: float = 0.0,
    ) -> dict:
        self.proyector.train()
        num_latents = getattr(self.proyector, "num_latents", 1)
        x = entradas_sensor.to(self.device).float()
        objetivos = objetivos.to(self.device).float()
        n_total = x.size(0)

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
            raw = self.proyector(x_train)
            pred = F.normalize(raw, dim=-1)

            pred_flat = F.normalize(pred.reshape(x_train.size(0), -1), dim=-1)
            obj_flat = F.normalize(obj_train.reshape(x_train.size(0), -1), dim=-1)

            logits = (pred_flat @ obj_flat.T) / temperatura
            loss_infonce = 0.5 * (F.cross_entropy(logits, etiquetas) + F.cross_entropy(logits.T, etiquetas))
            loss_cos = (1.0 - (pred * obj_train).sum(dim=-1)).mean()
            loss_norma = ((raw.norm(dim=-1) - escala_nativa) ** 2).mean() * 0.05

            loss = loss_infonce + peso_coseno * loss_cos + loss_norma
            loss.backward()
            opt.step()
            scheduler.step()
            loss_final = float(loss.item())

        self.proyector.eval()
        with torch.no_grad():
            pred_tr = F.normalize(self.proyector(x_train), dim=-1)
            pred_va = F.normalize(self.proyector(x_val), dim=-1)
            sim_train = (pred_tr * obj_train).sum(dim=-1).mean().item()
            sim_val = (pred_va * obj_val).sum(dim=-1).mean().item()

        dim_objetivo = int(objetivos.shape[-1])
        self.ultima_metrica = {
            "loss_final": round(loss_final, 5),
            "alineacion_coseno": round(float(sim_val), 4),
            "alineacion_train": round(float(sim_train), 4),
            "alineacion_val": round(float(sim_val), 4),
            "num_latents": num_latents,
            "dim_objetivo": dim_objetivo,
            "escala_nativa_l2": round(float(escala_nativa), 4),
            "muestras": n_total,
            "certificado_onp": bool(sim_val >= 0.75),
        }
        return self.ultima_metrica

    def entrenar_cartucho(
        self,
        entradas_sensor: torch.Tensor,
        textos_objetivo: list[str],
        epochs: int = 240,
        lr: float = 2e-3,
        temperatura: float = 0.07,
        peso_coseno: float = 2.5,
        val_ratio: float = 0.0,
    ) -> dict:
        num_latents = getattr(self.proyector, "num_latents", 1)
        objetivos, escala_nativa = self._extraer_objetivos_capa0(textos_objetivo, num_latents=num_latents)
        return self._optimizar_proyector(
            entradas_sensor=entradas_sensor,
            objetivos=objetivos,
            escala_nativa=escala_nativa,
            epochs=epochs,
            lr=lr,
            temperatura=temperatura,
            peso_coseno=peso_coseno,
            val_ratio=val_ratio,
        )

    def entrenar_cartucho_profundo(
        self,
        entradas_sensor: torch.Tensor,
        textos_objetivo: list[str],
        perfil: PerfilCapasONP,
        epochs: int = 240,
        lr: float = 2e-3,
        temperatura: float = 0.07,
        peso_coseno: float = 2.5,
        val_ratio: float = 0.20,
    ) -> dict:
        """Calibra un cartucho ONP-v2 contra los estados ocultos reales en perfil.capa_inicio."""
        num_latents = getattr(self.proyector, "num_latents", 1)
        objetivos, escala_nativa = self._extraer_objetivos_capa_intermedia(
            textos_objetivo, perfil=perfil, num_latents=num_latents
        )
        metrica = self._optimizar_proyector(
            entradas_sensor=entradas_sensor,
            objetivos=objetivos,
            escala_nativa=escala_nativa,
            epochs=epochs,
            lr=lr,
            temperatura=temperatura,
            peso_coseno=peso_coseno,
            val_ratio=val_ratio,
        )
        metrica["capa_objetivo"] = perfil.capa_inicio
        self.ultima_metrica = metrica
        return metrica
    def entrenar_cartucho_qwen4(
        self,
        bridge: Any,
        entradas_sensor: torch.Tensor,
        textos_objetivo: list[str],
        epochs: int = 240,
        lr: float = 2e-3,
        temperatura: float = 0.07,
        peso_coseno: float = 2.5,
        val_ratio: float = 0.20,
    ) -> dict:
        if not bridge.polystrata_disponible():
            raise ConnectionError("PolyStrata (:8080) no esta disponible para extraer embeddings de Qwen 4 35B.")

        cache_embs: dict[str, torch.Tensor] = {}
        for txt in dict.fromkeys(textos_objetivo):
            emb = bridge.obtener_embedding_qwen4(txt)
            if emb is None:
                raise ConnectionError(
                    "PolyStrata (:8080) respondio pero /v1/embeddings no devolvio vectores (activa --embeddings en llama-server)."
                )
            cache_embs[txt] = emb.float()

        objetivos = torch.stack([cache_embs[t] for t in textos_objetivo], dim=0)
        num_latents = getattr(self.proyector, "num_latents", 1)
        if num_latents > 1:
            objetivos = objetivos.unsqueeze(1).expand(-1, num_latents, -1)

        return self._optimizar_proyector(
            entradas_sensor=entradas_sensor,
            objetivos=F.normalize(objetivos, dim=-1),
            escala_nativa=1.0,
            epochs=epochs,
            lr=lr,
            temperatura=temperatura,
            peso_coseno=peso_coseno,
            val_ratio=val_ratio,
        )

    def exportar_cartucho(
        self,
        ruta: str | Path,
        modalidad: str,
        protocol_version: str = "ONP-v1.0",
        modelo_destino: str = "huginn-3.5b",
        perfil: PerfilCapasONP | None = None,
    ) -> Path:
        p = Path(ruta)
        p.parent.mkdir(parents=True, exist_ok=True)
        dim_obj = int(self.ultima_metrica.get("dim_objetivo", 5280))
        manifest: dict[str, Any] = {
            "preferred_families": [modelo_destino, "huginn-3.5b", "qwen4-35b"],
            "dim_latente": dim_obj,
            "dim_huginn": dim_obj,
            "num_latents": self.ultima_metrica.get("num_latents", 4),
            "dtype": "float16",
        }
        if perfil is not None:
            manifest["perfil_capas"] = perfil.to_manifest()

        torch.save({
            "protocol_version": protocol_version,
            "protocolo": "ONP-Cartridge-v2" if protocol_version.startswith("ONP-v2") else "ONP-Cartridge-v1",
            "modalidad": modalidad,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "alineacion_coseno": self.ultima_metrica.get("alineacion_coseno", 0.0),
            "num_latents": self.ultima_metrica.get("num_latents", 4),
            "escala_nativa_l2": self.ultima_metrica.get("escala_nativa_l2", 1.0),
            "certificado_onp": self.ultima_metrica.get("certificado_onp", False),
            "manifest": manifest,
            "state_dict": {k: v.detach().cpu().half() for k, v in self.proyector.state_dict().items()},
        }, p)
        return p

    def cargar_cartucho(self, ruta: str | Path) -> dict:
        data = torch.load(ruta, map_location=self.device, weights_only=True)
        self.proyector.load_state_dict({k: v.float().to(self.device) for k, v in data["state_dict"].items()})
        self.proyector.eval()
        return data
