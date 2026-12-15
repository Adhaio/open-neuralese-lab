"""TDD (hallazgo M1): tests unitarios del validador de rutas seguras de mcp_neuralese.py.

El validador debe resolver cualquier ruta con Path.resolve() y exigir que quede
ESTRICTAMENTE dentro del directorio base permitido (NEURALESE_BASE_DIR o el
directorio del laboratorio). Los intentos de path traversal (..) y las rutas
absolutas externas deben lanzar ValueError con marcas claras.
"""
from pathlib import Path

import pytest

import mcp_neuralese
from mcp_neuralese import directorio_base_permitido, validar_ruta_segura


def test_base_por_defecto_es_el_directorio_del_lab(monkeypatch):
    monkeypatch.delenv("NEURALESE_BASE_DIR", raising=False)
    assert directorio_base_permitido() == Path(mcp_neuralese.__file__).resolve().parent


def test_base_configurada_por_variable_de_entorno(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    assert directorio_base_permitido() == tmp_path.resolve()


def test_acepta_ruta_absoluta_dentro_del_base(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    f = tmp_path / "artifacts" / "x.pt"
    f.parent.mkdir()
    f.write_bytes(b"")
    assert validar_ruta_segura(str(f)) == f.resolve()


def test_acepta_ruta_relativa_dentro_del_base(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    esperado = (tmp_path / "data" / "memoria.pt").resolve()
    assert validar_ruta_segura(Path("data") / "memoria.pt") == esperado


def test_bloquea_path_traversal_con_dedos_puntos(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # Sube niveles con ".." hasta salir del directorio base permitido.
    with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
        validar_ruta_segura("artifacts/../../../Windows/System32/config/SAM")


def test_bloquea_ruta_absoluta_externa(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
        validar_ruta_segura(r"C:\Windows\System32\config\SAM")


def test_bloquea_hermano_con_prefijo_similar(tmp_path, monkeypatch):
    # Ataque clásico de prefijo: base=tmp_path, ruta=tmp_path_hermano.
    # No debe confundirse el base con un directorio hermano de nombre más largo.
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    externo = tmp_path.parent / (tmp_path.name + "_hermano") / "secreto.pt"
    with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
        validar_ruta_segura(str(externo))


def test_bloquea_ruta_vacia_o_en_blanco(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    for mala in ("", "   ", None):
        with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
            validar_ruta_segura(mala)


def test_base_explicita_tiene_prioridad_sobre_entorno(tmp_path, monkeypatch):
    base_a = tmp_path / "a"
    base_a.mkdir()
    archivo = base_a / "ok.pt"
    archivo.write_bytes(b"")
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path / "otro"))
    # La base explícita manda; la ruta está dentro de base_a pero NO del base de entorno.
    assert validar_ruta_segura(str(archivo), base=base_a) == archivo.resolve()
    with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
        validar_ruta_segura(str(archivo))


def test_validador_resuelve_symlinks_hacia_fuera(tmp_path, monkeypatch):
    # Si el enlace simbólico apunta fuera del base, la ruta resuelta debe bloquearse.
    monkeypatch.setenv("NEURALESE_BASE_DIR", str(tmp_path))
    externo = tmp_path.parent / "fuera_enlazado.pt"
    externo.write_bytes(b"")
    enlace = tmp_path / "enlazado.pt"
    try:
        enlace.symlink_to(externo)
    except OSError:
        pytest.skip("Sin permisos para crear enlaces simbólicos en este sistema")
    with pytest.raises(ValueError, match="RUTA_BLOQUEADA"):
        validar_ruta_segura(str(enlace))