import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import torch
from src.adapters.codigo import AdaptadorCodigo

EXCLUIR_DIRS_DEFAULT = {".venv", "venv", "__pycache__", ".git", ".pytest_cache", "node_modules", "artifacts"}


def _escanear_py(raiz: Path, excluir_dirs: set[str] | None = None) -> dict[str, tuple[float, int]]:
    """Devuelve {ruta_relativa_posix: (mtime, size)} de los archivos .py del repositorio."""
    excluir = excluir_dirs or EXCLUIR_DIRS_DEFAULT
    estado: dict[str, tuple[float, int]] = {}
    for ruta in sorted(raiz.rglob("*.py")):
        if any(parte in excluir for parte in ruta.parts):
            continue
        st = ruta.stat()
        rel = ruta.relative_to(raiz).as_posix()
        estado[rel] = (st.st_mtime, st.st_size)
    return estado


def _extraer_unidades_de_archivo(raiz: Path, ruta_abs: Path) -> list[dict]:
    """Extrae unidades AST de un único archivo .py usando la misma lógica de AdaptadorCodigo."""
    import ast
    try:
        src = ruta_abs.read_text(encoding="utf-8", errors="ignore")
        arbol = ast.parse(src)
    except SyntaxError:
        return []

    rel = ruta_abs.relative_to(raiz).as_posix()
    lineas = src.splitlines()
    unidades = []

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
def sincronizar_memoria_incremental(
    motor: Any,
    ruta_repo: str | Path,
    ruta_memoria: str | Path,
    num_steps: int | None = None,
) -> dict:
    """
    Sincroniza incrementalmente memoria_viva.pt (estándar ONP-v1.0).
    Re-codifica únicamente los archivos .py cuyo mtime o tamaño cambió en disco.
    Mantiene las claves 'docs' y 'banco' para compatibilidad total con weights_only=True
    y Modo Mapa Dormido (0 VRAM).
    """
    raiz = Path(ruta_repo).resolve()
    destino = Path(ruta_memoria).resolve()
    destino.parent.mkdir(parents=True, exist_ok=True)

    # 1. Leer estado previo en disco (compatible con weights_only=True)
    indice_previo: dict[str, dict] = {}
    docs_previos: list[str] = []
    banco_previo: torch.Tensor | None = None

    if destino.exists():
        data = torch.load(destino, map_location="cpu", weights_only=True)
        if isinstance(data, dict) and data.get("protocol_version") == "ONP-v1.0":
            indice_previo = data.get("indice_archivos", {})
            docs_previos = data.get("docs", [])
            banco_previo = data.get("banco")

    # 2. Comparar mtime/size actual en disco
    estado_disco = _escanear_py(raiz)
    eliminados = set(indice_previo.keys()) - set(estado_disco.keys())
    hubo_cambios = bool(eliminados) or not destino.exists()

    stats = {"reutilizados": 0, "actualizados": 0, "eliminados": len(eliminados)}
    dtype_banco = getattr(motor, "perfil_hw", {}).get("dtype_banco", torch.bfloat16)

    docs_finales: list[str] = []
    bloques_tensores: list[torch.Tensor] = []
    nuevo_indice: dict[str, dict] = {}

    for rel in sorted(estado_disco.keys()):
        mtime, size = estado_disco[rel]
        meta_prev = indice_previo.get(rel)

        puede_reutilizar = (
            meta_prev is not None
            and abs(meta_prev.get("mtime", -1.0) - mtime) < 1e-6
            and meta_prev.get("size", -1) == size
            and banco_previo is not None
        )

        if puede_reutilizar:
            ini, fin = meta_prev["slice"]
            sub_docs = docs_previos[ini:fin]
            sub_banco = banco_previo[ini:fin].detach().cpu().to(dtype_banco)
            stats["reutilizados"] += 1
        else:
            unidades = _extraer_unidades_de_archivo(raiz, raiz / rel)
            sub_docs = [u["texto_latente"] for u in unidades]
            if sub_docs:
                sub_banco = motor.pensar_lote_latente(sub_docs, num_steps=num_steps).detach().cpu().to(dtype_banco)
            else:
                sub_banco = torch.empty((0, 0), dtype=dtype_banco)
            hubo_cambios = True
            stats["actualizados"] += 1

        ini_nuevo = len(docs_finales)
        if sub_docs:
            docs_finales.extend(sub_docs)
            bloques_tensores.append(sub_banco)
        fin_nuevo = len(docs_finales)

        nuevo_indice[rel] = {
            "mtime": mtime,
            "size": size,
            "slice": [ini_nuevo, fin_nuevo],
        }

    # 3. Ensamblar banco final
    validos = [b for b in bloques_tensores if b.numel() > 0]
    if validos:
        banco_final = torch.cat(validos, dim=0).to(dtype_banco)
    else:
        dim = banco_previo.shape[-1] if (banco_previo is not None and banco_previo.ndim == 2 and banco_previo.shape[-1] > 0) else 1024
        banco_final = torch.zeros((0, dim), dtype=dtype_banco)

    hidden_dim = int(banco_final.shape[-1]) if banco_final.ndim == 2 else 1024

    payload = {
        "protocol_version": "ONP-v1.0",
        "cartridge_id": "memoria_viva_repo",
        "modality": "repo_ast",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": {
            "preferred_families": ["huginn-3.5b", "qwen4-35b", "qwen3"],
            "hidden_dim": hidden_dim,
            "dtype": str(dtype_banco).replace("torch.", ""),
        },
        "indice_archivos": nuevo_indice,
        "docs": docs_finales,
        "banco": banco_final,
    }

    # 4. Guardado atómico solo si hubo cambios
    if hubo_cambios:
        tmp = destino.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, destino)

    return {
        "docs": docs_finales,
        "banco": banco_final,
        "stats": stats,
        "hubo_cambios": hubo_cambios,
    }
