from pathlib import Path
import sqlite3
import time
from typing import Any
import torch
import torch.nn.functional as F

import hashlib
import math
import re

class _CodificadorEpisodicoZeroVRAM:
    """Codificador disperso Unicode + IDF 100% agnostico de idioma (es/en/vi/ja/zh, sin stopwords hardcodeadas)."""
    def __init__(self, dim_out: int = 512) -> None:
        self.dim_out = dim_out
        self.idf: dict[str, float] = {}

    @staticmethod
    def _extraer_features(texto: str) -> list[str]:
        limpio = re.sub(r"[^\w./:-]+", " ", texto.lower(), flags=re.UNICODE).strip()
        if not limpio:
            return []
        feats: list[str] = []
        for tok in limpio.split():
            # CJK (japones/chino) suele tener tokens cortos de 1-3 caracteres con alta carga semantica
            es_cjk = any("\u3040" <= ch <= "\u9fff" for ch in tok)
            if es_cjk:
                feats.append(tok)
                if len(tok) >= 2:
                    feats.extend(tok[i:i+2] for i in range(len(tok) - 1))
            elif len(tok) >= 2:
                feats.append(tok)
                if len(tok) >= 4:
                    feats.extend(tok[i:i+4] for i in range(len(tok) - 3))
        return feats

    def ajustar_idf(self, textos: list[str]) -> None:
        n_docs = max(1, len(textos))
        df: dict[str, int] = {}
        for t in textos:
            for f in set(self._extraer_features(t)):
                df[f] = df.get(f, 0) + 1
        # Ponderacion cuadratica de IDF: suprime automaticamente particulas frecuentes en cualquier idioma
        self.idf = {f: (math.log((n_docs + 1.0) / (c + 1.0)) ** 1.5) + 0.25 for f, c in df.items()}

    def _vectorizar_uno(self, texto: str) -> torch.Tensor:
        vec = torch.zeros(self.dim_out, dtype=torch.float32)
        feats = self._extraer_features(texto)
        if not feats:
            return vec
        for feat in feats:
            peso = self.idf.get(feat, 0.0)
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val_u64 = int.from_bytes(h, "little")
            idx = val_u64 % self.dim_out
            signo = 1.0 if ((val_u64 >> 63) & 1) == 0 else -1.0
            vec[idx] += signo * peso
        return vec

    def codificar_lote(self, textos: list[str], entrenar_idf: bool = False) -> torch.Tensor:
        if not textos:
            return torch.zeros((0, self.dim_out), dtype=torch.float32)
        if entrenar_idf:
            self.ajustar_idf(textos)
        return torch.stack([self._vectorizar_uno(t) for t in textos], dim=0)

MEMORIA_EPISODICA_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "memoria_episodica_jarvis_onp.pt"

class ProyectorMemoriaEpisodicaONP:
    """
    Proyecta la memoria episodica real de jarvis_memoria.db (memoria_vectores,
    investigaciones, diagnostico_incidencias) a un banco latente vivo en CPU
    (0 MB VRAM, < 5 ms por consulta) con abstencion segura ante consultas OOD.
    """

    def __init__(self, dim_latente: int = 512, umbral_sim_min: float = 0.28) -> None:
        self.dim_latente = dim_latente
        self.umbral_sim_min = umbral_sim_min
        self.codificador = _CodificadorEpisodicoZeroVRAM(dim_out=dim_latente)
        self.entradas: list[dict[str, str]] = []
        self.banco_norm: torch.Tensor | None = None

    @staticmethod
    def _leer_filas_sqlite_ro(db_path: Path) -> list[dict[str, str]]:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=3.0)
        try:
            cur = con.cursor()
            tablas = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            registros: list[dict[str, str]] = []

            if "memoria_vectores" in tablas:
                for doc_id, tipo, titulo, texto, ruta in cur.execute(
                    "SELECT doc_id, tipo, titulo, texto, ruta FROM memoria_vectores"
                ):
                    t_str = f"[{tipo or 'mem'}] {titulo or ''}: {texto or ''}".strip()
                    if t_str:
                        registros.append({
                            "id": str(doc_id or ""),
                            "fuente": f"memoria_vectores:{tipo or 'general'}",
                            "titulo": str(titulo or ""),
                            "ruta": str(ruta or ""),
                            "texto": t_str[:800],
                        })

            if "investigaciones" in tablas:
                for inv_id, tema, estado, hallazgos in cur.execute(
                    "SELECT id, tema_original, estado, hallazgos_json FROM investigaciones"
                ):
                    t_str = f"[investigacion:{estado or ''}] {tema or ''}: {str(hallazgos or '')[:450]}".strip()
                    if t_str:
                        registros.append({
                            "id": f"inv_{inv_id}",
                            "fuente": "investigaciones",
                            "titulo": str(tema or ""),
                            "ruta": "",
                            "texto": t_str,
                        })

            if "diagnostico_incidencias" in tablas:
                for inc_id, mod, arch, err, diag in cur.execute(
                    "SELECT id, modulo, archivo, error_msg, diagnostico_ia FROM diagnostico_incidencias"
                ):
                    t_str = f"[incidencia:{mod or ''}] {arch or ''} -> {err or ''} | {str(diag or '')[:350]}".strip()
                    if t_str:
                        registros.append({
                            "id": f"inc_{inc_id}",
                            "fuente": "diagnostico_incidencias",
                            "titulo": f"{mod or ''} ({arch or ''})",
                            "ruta": str(arch or ""),
                            "texto": t_str,
                        })
            return registros
        finally:
            con.close()

    def indexar_sqlite(self, db_path: Path, ruta_salida: Path | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        registros = self._leer_filas_sqlite_ro(Path(db_path))
        self.entradas = registros
        if not registros:
            self.banco_norm = None
            return {"ok": True, "total_unidades": 0, "latencia_ms": 0.0, "vram_mb": 0}

        textos = [r["texto"] for r in registros]
        banco = self.codificador.codificar_lote(textos, entrenar_idf=True)  # (N, D) en CPU, 0 MB VRAM
        self.banco_norm = F.normalize(banco.float(), dim=-1)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if ruta_salida is not None:
            self.guardar(ruta_salida)

        return {
            "ok": True,
            "total_unidades": len(registros),
            "memoria_kb": round((self.banco_norm.nelement() * 4) / 1024.0, 1),
            "latencia_ms": dt_ms,
            "vram_mb": 0,
        }

    def consultar(self, pregunta: str, top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_txt = (pregunta or "").strip()
        if not q_txt or self.banco_norm is None or not self.entradas:
            return {
                "estado": "ABSTENCION_SEGURA",
                "motivo": "Banco episodico vacio o consulta vacia.",
                "resultados": [],
                "latencia_ms": 0.0,
                "vram_mb": 0,
            }

        q_vec = F.normalize(self.codificador.codificar_lote([q_txt]).float(), dim=-1)  # (1, D)
        sims = torch.matmul(q_vec, self.banco_norm.T).squeeze(0)  # (N,)
        k = min(max(1, top_k), sims.numel())
        vals, idxs = torch.topk(sims, k=k)
        sim_max = float(vals[0].item())
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if sim_max < self.umbral_sim_min:
            return {
                "estado": "ABSTENCION_SEGURA",
                "tipo_rechazo": "SIN_RECUERDO_FIABLE_OOD",
                "similitud_max": round(sim_max, 4),
                "resultados": [],
                "latencia_ms": dt_ms,
                "vram_mb": 0,
            }

        resultados = []
        for s_val, idx_t in zip(vals.tolist(), idxs.tolist()):
            if s_val < self.umbral_sim_min * 0.85:
                continue
            item = dict(self.entradas[idx_t])
            item["similitud"] = round(float(s_val), 4)
            resultados.append(item)

        return {
            "estado": "RECUERDO_ENCONTRADO",
            "similitud_max": round(sim_max, 4),
            "resultados": resultados,
            "latencia_ms": dt_ms,
            "vram_mb": 0,
        }

    def guardar(self, ruta: Path = MEMORIA_EPISODICA_PATH) -> Path:
        ruta_p = Path(ruta)
        ruta_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "protocolo": "ONP-v3.0-episodica",
                "dim_latente": self.dim_latente,
                "umbral_sim_min": self.umbral_sim_min,
                "entradas": self.entradas, "idf": self.codificador.idf,
                "banco_norm": self.banco_norm.cpu() if self.banco_norm is not None else None,
            },
            ruta_p,
        )
        return ruta_p

    @classmethod
    def cargar(cls, ruta: Path = MEMORIA_EPISODICA_PATH) -> "ProyectorMemoriaEpisodicaONP":
        ckpt = torch.load(Path(ruta), map_location="cpu", weights_only=True)
        inst = cls(
            dim_latente=int(ckpt.get("dim_latente", 512)),
            umbral_sim_min=float(ckpt.get("umbral_sim_min", 0.28)),
        )
        inst.entradas = list(ckpt.get("entradas", [])); inst.codificador.idf = dict(ckpt.get("idf", {}))
        banco = ckpt.get("banco_norm")
        inst.banco_norm = banco.float() if banco is not None else None
        return inst