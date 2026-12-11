import ast
from pathlib import Path
import torch

class AdaptadorCodigo:
    """Extrae el grafo sintáctico (AST) de un repositorio y lo proyecta a memoria latente ONP-v1."""

    def __init__(self, motor):
        self.motor = motor

    @staticmethod
    def extraer_unidades_ast(raiz: Path, excluir_dirs: set[str] | None = None) -> list[dict]:
        """Recorre archivos .py y extrae funciones/clases con sus dependencias reales."""
        excluir = excluir_dirs or {".venv", "venv", "__pycache__", ".git", ".pytest_cache", "node_modules"}
        unidades = []

        for ruta in sorted(raiz.rglob("*.py")):
            if any(parte in excluir for parte in ruta.parts):
                continue
            try:
                src = ruta.read_text(encoding="utf-8", errors="ignore")
                arbol = ast.parse(src)
            except SyntaxError:
                continue

            rel = ruta.relative_to(raiz).as_posix()
            lineas = src.splitlines()

            for nodo in ast.walk(arbol):
                if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    tipo = "class" if isinstance(nodo, ast.ClassDef) else "func"
                    doc = ast.get_docstring(nodo) or ""
                    llamadas = sorted({
                        n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                        for n in ast.walk(nodo)
                        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
                    })
                    inicio = max(0, nodo.lineno - 1)
                    fin = min(len(lineas), getattr(nodo, "end_lineno", nodo.lineno + 12))
                    fragmento = "\n".join(lineas[inicio : min(fin, inicio + 16)])

                    resumen_estructural = (
                        f"[CODE:{tipo}] {rel}:{nodo.lineno} -> {nodo.name} | "
                        f"calls={','.join(llamadas[:10]) or 'none'} | "
                        f"doc={doc[:140]} | src={fragmento[:280]}"
                    )
                    unidades.append({
                        "archivo": rel,
                        "linea": nodo.lineno,
                        "nombre": nodo.name,
                        "tipo": tipo,
                        "llamadas": llamadas,
                        "texto_latente": resumen_estructural,
                    })
        return unidades

    @torch.no_grad()
    def indexar_repositorio(self, ruta_repo: str | Path, num_steps: int | None = None) -> dict:
        """Digiere todas las funciones y clases del repositorio en lotes paralelos."""
        raiz = Path(ruta_repo)
        unidades = self.extraer_unidades_ast(raiz)
        if not unidades:
            return {"unidades": [], "banco": None}
        textos = [u["texto_latente"] for u in unidades]
        banco = self.motor.pensar_lote_latente(textos, num_steps=num_steps)
        return {"unidades": unidades, "banco": banco}

    @torch.no_grad()
    def consultar_codigo(self, pregunta: str, indice: dict, top_k: int = 3, num_steps: int | None = None) -> dict:
        """Navega el grafo de código en espacio latente multi-hop sin meter el repo en el prompt."""
        unidades = indice["unidades"]
        banco = indice["banco"]
        textos = [u["texto_latente"] for u in unidades]
        res = self.motor.pensar_enjambre_multihop(pregunta, banco, docs_texto=textos, top_k=top_k, num_steps=num_steps)
        hallazgos = [unidades[i] for i in res["indices"]]
        return {
            "hallazgos": hallazgos,
            "latencia_ms": res["latencia_ms"],
            "confianza": res["confianza"],
            "tokens_generados": 0,
            "modalidad": "codigo",
        }
