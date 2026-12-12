import json
import urllib.request
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F

UMBRAL_CERTIFICACION_ONP = 0.75

class ONPBridge:
    """
    Puente Universal ONP-v1/v2: desacopla los cartuchos ligeros (KB) de cualquier modelo base
    especifico (Huginn) para conectarlos con Qwen 4 35B (PolyStrata :8080) o modelos nube via MCP.
    """

    def __init__(self, polystrata_url: str = "http://127.0.0.1:8080"):
        self.polystrata_url = polystrata_url.rstrip("/")

    @staticmethod
    def inspeccionar_cartucho(ruta_cartucho: str | Path) -> dict[str, Any]:
        """
        Lee los metadatos autodescriptivos de un cartucho ONP sin requerir GPU ni modelo cargado.
        Aplica regla de seguridad: rechaza inyeccion latente si alineacion_coseno < 0.75.
        """
        ruta = Path(ruta_cartucho)
        if not ruta.exists():
            raise FileNotFoundError(f"Cartucho no encontrado: {ruta}")

        data = torch.load(ruta, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError("Formato de cartucho invalido (se esperaba diccionario ONP).")

        version = data.get("protocol_version") or data.get("protocolo") or "desconocido"
        modalidad = data.get("modalidad") or data.get("modality") or "desconocida"
        score = float(data.get("alineacion_coseno", 1.0 if modalidad == "repo_ast" else 0.0))
        certificado = bool(score >= UMBRAL_CERTIFICACION_ONP)
        peso_kb = round(ruta.stat().st_size / 1024.0, 2)

        return {
            "archivo": ruta.name,
            "peso_kb": peso_kb,
            "protocol_version": version,
            "modalidad": modalidad,
            "alineacion_coseno": round(score, 4),
            "certificado_onp": certificado,
            "modo_operacion": "INYECCION_LATENTE_DIRECTA" if certificado else "FALLBACK_SEGURO_TEXTO",
            "manifest": data.get("manifest", {}),
            "num_docs": len(data.get("docs", [])),
        }

    def polystrata_disponible(self, timeout: float = 1.0) -> bool:
        """Comprueba si el servidor local Qwen 4 35B (PolyStrata) esta escuchando."""
        for endpoint in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{self.polystrata_url}{endpoint}", method="GET")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                continue
        return False

    def obtener_embedding_qwen4(self, texto: str, timeout: float = 5.0) -> torch.Tensor | None:
        """
        Extrae el vector latente nativo desde Qwen 4 35B (PolyStrata :8080) si el endpoint
        de embeddings esta activo, permitiendo calibrar cartuchos sin cargar PyTorch en VRAM.
        """
        payload = json.dumps({"input": texto, "model": "qwen4-35b"}).encode("utf-8")
        for endpoint in ("/v1/embeddings", "/embeddings"):
            try:
                req = urllib.request.Request(
                    f"{self.polystrata_url}{endpoint}",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    if "data" in body and body["data"]:
                        emb = body["data"][0].get("embedding")
                    elif "embedding" in body:
                        emb = body["embedding"]
                    else:
                        emb = None
                    if emb:
                        t = torch.tensor(emb, dtype=torch.float32)
                        return F.normalize(t, dim=-1)
            except Exception:
                continue
        return None

    def consultar_qwen4_con_cartucho(
        self,
        pregunta: str,
        ruta_cartucho: str | Path,
        top_k: int = 3,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """
        Conecta un cartucho ONP (memoria_viva.pt o telemetria/vision) con Qwen 4 35B en PolyStrata.
        Entrega un contexto ultra-comprimido (<150 tokens en lugar de todo el repositorio)
        manteniendo 0 MB extra de VRAM.
        """
        meta = self.inspeccionar_cartucho(ruta_cartucho)
        data = torch.load(ruta_cartucho, map_location="cpu", weights_only=True)
        docs = data.get("docs", [])

        contexto_seleccionado: list[str] = []
        if docs:
            # Recuperacion lexica ultrarrapida sin gastar VRAM
            palabras = {p.lower() for p in pregunta.split() if len(p) > 2}
            puntuados = []
            for d in docs:
                d_low = d.lower()
                score = sum(1 for p in palabras if p in d_low)
                puntuados.append((score, d))
            puntuados.sort(key=lambda x: x[0], reverse=True)
            contexto_seleccionado = [d for _, d in puntuados[:top_k]]

        resumen_cartucho = (
            f"[Cartucho ONP: {meta['archivo']} | Mod: {meta['modalidad']} | "
            f"Coseno: {meta['alineacion_coseno']} | Modo: {meta['modo_operacion']}]\n"
            + ("\n".join(f"- {c}" for c in contexto_seleccionado) if contexto_seleccionado else "Estado sensorial certificado activo.")
        )

        if not self.polystrata_disponible(timeout=1.0):
            return {
                "ok": False,
                "motivo": "PolyStrata (:8080) apagado; contexto destilado listo en modo offline.",
                "meta_cartucho": meta,
                "contexto_comprimido": resumen_cartucho,
            }

        body = json.dumps({
            "model": "qwen4-35b",
            "messages": [
                {"role": "system", "content": "Eres un ingeniero experto operando sobre el protocolo Open Neuralese (ONP). Responde de forma directa y concisa usando el contexto comprimido del cartucho."},
                {"role": "user", "content": f"{resumen_cartucho}\n\nConsulta: {pregunta}"},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
            "reasoning_effort": "low",
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.polystrata_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            msg = out["choices"][0]["message"]
            respuesta = (msg.get("content") or msg.get("reasoning_content") or "").strip()

        return {
            "ok": True,
            "modelo_destino": "Qwen 4 35B (PolyStrata :8080)",
            "meta_cartucho": meta,
            "contexto_comprimido": resumen_cartucho,
            "respuesta": respuesta,
        }

import hashlib

class CodificadorZeroVRAM:
    """
    Codificador ligero determinista en CPU (0 MB VRAM, <50ms) para sincronizar cartuchos
    ONP-v1.0 sin necesidad de cargar un modelo base (Huginn) en memoria.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.perfil_hw = {"dtype_banco": torch.bfloat16}

    def pensar_lote_latente(self, textos: list[str], num_steps: int | None = None) -> torch.Tensor:
        filas = []
        for t in textos:
            vals = [
                int.from_bytes(hashlib.sha256(f"{t}:{i}".encode("utf-8")).digest()[:4], "little") / 4294967295.0 - 0.5
                for i in range(self.dim)
            ]
            filas.append(torch.tensor(vals, dtype=torch.float32))
        return F.normalize(torch.stack(filas, dim=0), dim=-1).to(torch.bfloat16)
