import time
from pathlib import Path
import torch
import torch.nn.functional as F
from src.adapters.codigo import AdaptadorCodigo
from src.adapters.telemetria import AdaptadorTelemetria

INTENCIONES_BASE = {
    "DIAGNOSTICAR_HARDWARE": "GPU temperature voltage spike CPU memory overload system telemetry health check",
    "INDEXAR_CODIGO": "Index source code repository functions classes AST structure dependencies",
    "CONSULTAR_CODIGO": "Where is function implemented in code file line number bug fix",
    "CONSULTAR_MEMORIA": "Find information in documents PDF notes logs root cause summary",
}

class AgenteNeuralese:
    """Agente autonomo que percibe, decide acciones en espacio latente (0 tokens) y ejecuta herramientas."""

    def __init__(self, motor, carpeta_vigilada: str | Path | None = None):
        self.motor = motor
        self.adaptador_codigo = AdaptadorCodigo(motor)
        self.adaptador_tel = AdaptadorTelemetria(motor)
        self.carpeta_vigilada = Path(carpeta_vigilada) if carpeta_vigilada else None
        self._huella_archivos: dict[str, float] = {}
        self._banco_intenciones: torch.Tensor | None = None
        self._nombres_intenciones = list(INTENCIONES_BASE.keys())

    def calibrar_router_latente(self) -> None:
        textos = [INTENCIONES_BASE[k] for k in self._nombres_intenciones]
        self._banco_intenciones = self.motor.pensar_lote_latente(textos, num_steps=6)

    @torch.no_grad()
    def decidir_accion(self, estimulo: str) -> dict:
        if self._banco_intenciones is None:
            self.calibrar_router_latente()
        t0 = time.perf_counter()
        v = F.normalize(self.motor.pensar_latente(estimulo, num_steps=6)["vector"].unsqueeze(0), dim=-1)
        sims = (v @ self._banco_intenciones.T).squeeze(0)
        idx = int(torch.argmax(sims).item())
        return {
            "accion": self._nombres_intenciones[idx],
            "confianza": round(float(sims[idx].item()), 4),
            "latencia_decision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tokens_decision": 0,
        }

    def detectar_cambios_carpeta(self) -> list[str]:
        if not self.carpeta_vigilada or not self.carpeta_vigilada.exists():
            return []
        excluir = {".venv", "venv", "__pycache__", ".git", ".pytest_cache", "node_modules", "artifacts"}
        modificados = []
        for ext in ("*.py", "*.md", "*.txt"):
            for f in self.carpeta_vigilada.rglob(ext):
                if any(p in excluir for p in f.parts):
                    continue
                clave = str(f)
                mtime = f.stat().st_mtime
                if self._huella_archivos.get(clave) != mtime:
                    self._huella_archivos[clave] = mtime
                    modificados.append(clave)
        return modificados
