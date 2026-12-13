import sqlite3
from pathlib import Path
from src.memoria_episodica_onp import ProyectorMemoriaEpisodicaONP

def test_proyector_memoria_episodica_indexa_consulta_y_abstiene_ood(tmp_path):
    db_test = tmp_path / "jarvis_test.db"
    con = sqlite3.connect(db_test)
    con.execute("CREATE TABLE memoria_vectores (doc_id TEXT, tipo TEXT, titulo TEXT, texto TEXT, ruta TEXT, vec BLOB)")
    con.execute("CREATE TABLE diagnostico_incidencias (id INT, modulo TEXT, archivo TEXT, error_msg TEXT, diagnostico_ia TEXT)")
    con.execute(
        "INSERT INTO memoria_vectores VALUES (?, ?, ?, ?, ?, ?)",
        ("d1", "nota", "Configuracion RTX 5070 Ti", "Ajuste de VRAM reserve en PolyStrata puerto 8080 para Qwen4 35B", "J:/PolyStrata", b""),
    )
    con.execute(
        "INSERT INTO diagnostico_incidencias VALUES (?, ?, ?, ?, ?)",
        (1, "media_vram_guard", "herramientas/media_vram_guard.py", "Throttling termico detectado en render 4K", "Bajar reserva VRAM"),
    )
    con.commit()
    con.close()

    ruta_pt = tmp_path / "episodica_test.pt"
    proy = ProyectorMemoriaEpisodicaONP(dim_latente=256, umbral_sim_min=0.25)
    stats = proy.indexar_sqlite(db_test, ruta_salida=ruta_pt)
    assert stats["ok"] is True
    assert stats["total_unidades"] == 2
    assert stats["vram_mb"] == 0
    assert ruta_pt.exists()

    cargado = ProyectorMemoriaEpisodicaONP.cargar(ruta_pt)
    res_ok = cargado.consultar("reserva VRAM PolyStrata Qwen4", top_k=2)
    assert res_ok["estado"] == "RECUERDO_ENCONTRADO"
    assert res_ok["vram_mb"] == 0
    assert "PolyStrata" in res_ok["resultados"][0]["texto"]

    res_ood = cargado.consultar("receta tradicional de paella valenciana con azafran", top_k=2)
    assert res_ood["estado"] == "ABSTENCION_SEGURA"
    assert res_ood["vram_mb"] == 0