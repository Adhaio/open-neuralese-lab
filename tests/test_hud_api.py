"""Tests offline del HUD (app_neuralese.py) con TestClient.

MotorNeuralese se mockea por completo: no se carga ningún modelo ni GPU,
y al estar mockeados guardar_memoria/cargar_memoria nunca se toca el
artifacts real.
"""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DIM = 64  # dimensión latente de prueba


class _FakeTokenizer:
    """Tokenizer falso: cuenta tokens de forma determinista (sin red ni GPU)."""

    def encode(self, texto):
        return list(texto.split())


def _fake_motor() -> MagicMock:
    """Motor falso: latencia fija, vectores deterministas y síntesis fija."""
    motor = MagicMock()
    motor.tokenizer = _FakeTokenizer()
    motor.pensar_lote_latente.side_effect = lambda textos, num_steps=16: torch.nn.functional.normalize(torch.randn(len(textos), 10560), dim=-1); motor.pensar_latente.side_effect = lambda texto, num_steps=16, solo_ultimo=False: {
        "vector": torch.full((DIM,), float(len(texto))),
        "latencia_ms": 12.5,
        "bucles": num_steps,
        "tokens_generados": 0,
    }
    motor.pensar_enjambre_multihop.side_effect = (
        lambda consulta, banco_norm, docs_texto=None, top_k=3, num_steps=16: {
            "indices": list(range(min(top_k, banco_norm.shape[0]))),
            "latencia_ms": 3.25,
            "confianza": 0.8734,
            "tokens_generados": 0,
        }
    )
    motor.sintetizar_respuesta.side_effect = lambda pregunta, fragmentos, num_steps=12: (
        "Respuesta directa de prueba",
        "huginn-autonomo",
    )
    # Por defecto no hay memoria persistida; cada test que la necesite la define.
    motor.cargar_memoria.return_value = None
    # exportar/importar paquete son puros (torch save/load, sin modelo ni GPU):
    # se enlazan las implementaciones reales para probar el contrato ONP-v1.
    from src.neuralese_engine import MotorNeuralese

    # perfil_hw real (dict): /api/telemetria-sistema y /api/estado lo serializan.
    motor.perfil_hw = {"perfil": "ram-coproc", "dispositivo": "cpu", "steps_default": 6}
    motor.model_id, motor.device = "huginn-test", "cpu"
    motor.exportar_paquete_latente = types.MethodType(MotorNeuralese.exportar_paquete_latente, motor)
    motor.importar_paquete_latente = types.MethodType(MotorNeuralese.importar_paquete_latente, motor)
    return motor


@pytest.fixture(autouse=True)
def reset_globals(tmp_path, monkeypatch):
    """Aísla el estado global del módulo entre tests (banco latente y memoria en tmp_path)."""
    import app_neuralese as app_mod

    monkeypatch.setattr(app_mod, "MEMORIA_PATH_DEFAULT", tmp_path / "memoria_viva_test.pt")
    app_mod._MOTOR = None
    app_mod._MEMORIA_DOCS = []
    app_mod._BANCO_LATENTE = None
    yield


@pytest.fixture()
def client(reset_globals):
    """TestClient con el lifespan parcheado: _MOTOR se inyecta sin cargar GPU."""
    import app_neuralese as app_mod

    motor = _fake_motor()
    with patch.object(app_mod, "MotorNeuralese", lambda **kwargs: motor):
        with TestClient(app_mod.app) as c:
            yield c


def test_index_sirve_hud(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    cuerpo = r.text
    # Marcas de la interfaz: estado de memoria, ingesta (demo/estrés/subida),
    # tarjeta de Respuesta Directa y las dos tarjetas comparativas.
    for marca in (
        "id=\"docs\"",
        "id=\"pregunta\"",
        "MODO CLÁSICO",
        "MODO NEURALESE",
        "id=\"estado-memoria\"",
        "id=\"btn-stress\"",
        "id=\"input-archivo\"",
        "id=\"card-directa\"",
        "RESPUESTA DIRECTA",
        "id=\"hw-badge\"",
        "Repo-Brain (Indexar Código)",
        "id=\"repo-ruta\"",
        "id=\"btn-indexar-repo\"",
        "id=\"panel-telemetria\"",
        "id=\"tel-gpu-bar\"",
        "id=\"tel-cpu-bar\"",
        "id=\"tel-ram-bar\"",
        "id=\"tel-neu-tokens\"",
        "id=\"num-steps\"",
        "id=\"chk-sintetizar\"",
        "Redactar síntesis en texto",
    ):
        assert marca in cuerpo


def test_app_js_sirve_y_sin_librerias_externas(client: TestClient):
    r = client.get("/app.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]
    cuerpo = r.text
    for fn in (
        "cargarEstado", "cargarStress", "subirArchivo", "respuesta_directa", "indexarRepo",
        "pintaHardware", "pintaTelemetria", "pollTelemetria", "chk-sintetizar",
    ):
        assert fn in cuerpo


def test_demo_docs(client: TestClient):
    r = client.get("/api/demo-docs")
    assert r.status_code == 200
    docs = r.json()["documentos"]
    assert isinstance(docs, list)
    assert len(docs) >= 2
    assert all(isinstance(d, str) and d.strip() for d in docs)


def test_estado_memoria_vacia(client: TestClient):
    r = client.get("/api/estado")
    assert r.status_code == 200
    d = r.json()
    assert d["listo"] is True
    assert d["documentos_en_memoria"] == 0
    assert d["memoria_kb"] == 0.0


def test_estado_tras_ingestar(client: TestClient):
    client.post("/api/ingestar", json={"documentos": ["doc uno", "doc dos"], "num_steps": 4})
    d = client.get("/api/estado").json()
    assert d["documentos_en_memoria"] == 2
    assert d["memoria_kb"] > 0.0


def test_estado_recupera_memoria_viva(reset_globals):
    """Si hay memoria persistida, el lifespan la restaura y /api/estado la refleja."""
    motor = _fake_motor()
    motor.cargar_memoria.return_value = (["doc persistido"], torch.ones((1, DIM)))
    import app_neuralese as app_mod

    with patch.object(app_mod, "MotorNeuralese", lambda **kwargs: motor):
        with TestClient(app_mod.app) as c:
            assert motor.cargar_memoria.called
            d = c.get("/api/estado").json()
    assert d["documentos_en_memoria"] == 1
    assert d["memoria_kb"] > 0.0


def test_telemetria_sistema(client: TestClient):
    """GET /api/telemetria-sistema: contrato completo del panel Strata (offline)."""
    r = client.get("/api/telemetria-sistema")
    assert r.status_code == 200
    d = r.json()
    # Perfil de prueba: co-procesador RAM -> steps óptimo 6.
    assert d["steps_recomendado"] == 6
    assert d["dispositivo"] == "cpu"
    assert isinstance(d["modo_motor"], str)
    gpu = d["gpu"]
    assert isinstance(gpu["nombre"], str)
    assert gpu["vram_usada_gb"] >= 0.0
    assert gpu["vram_total_gb"] >= 0.0
    assert isinstance(gpu["disponible"], bool)
    cpu = d["cpu"]
    assert 0.0 <= cpu["pct"] <= 100.0
    assert cpu["nucleos"] >= 1
    assert cpu["hilos"] >= 1
    assert isinstance(cpu["mhz"], (int, float))
    ram = d["ram"]
    assert ram["total_gb"] > 0.0
    assert ram["usada_gb"] >= 0.0
    assert 0.0 <= ram["pct"] <= 100.0
    # Contador Neuralese: elementos en memoria latente + stats acumulados.
    assert d["memoria_latente"]["elementos"] == 0
    assert d["memoria_latente"]["kb"] >= 0.0
    stats = d["ahorro_acumulado"]
    assert stats["tokens_ahorrados"] >= 0
    assert stats["latencia_ultima_ms"] >= 0.0


def test_telemetria_refleja_ingesta_y_ahorro(client: TestClient):
    """Tras ingestar y comparar, el contador Neuralese refleja elementos y tokens ahorrados."""
    docs = ["checkout engine crashed", "reaper disabled configmap", "sat eu2 packet drop"]
    client.post("/api/ingestar", json={"documentos": docs, "num_steps": 4})
    d = client.get("/api/telemetria-sistema").json()
    assert d["memoria_latente"]["elementos"] == 3
    assert d["memoria_latente"]["kb"] > 0.0

    client.post(
        "/api/comparar",
        json={"pregunta": "¿qué falló?", "num_steps": 4, "top_k": 2, "sintetizar": True},
    )
    stats = client.get("/api/telemetria-sistema").json()["ahorro_acumulado"]
    assert stats["consultas"] >= 1
    assert stats["tokens_ahorrados"] >= 0
    assert stats["latencia_ultima_ms"] >= 0.0


def test_stress_docs_genera_100(client: TestClient):
    r = client.get("/api/stress-docs")
    assert r.status_code == 200
    docs = r.json()["documentos"]
    assert len(docs) == 100
    assert all(isinstance(d, str) and d.strip() for d in docs)
    # Corpus lo bastante grande para que el modo clásico se acerque al colapso.
    texto_completo = "\n".join(docs)
    assert len(texto_completo.split()) > 500


def test_ingestar(client: TestClient):
    docs = ["log alpha crash", "log beta timeout", "log gamma drift"]
    r = client.post("/api/ingestar", json={"documentos": docs, "num_steps": 8})
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["total_docs"] == 3
    assert d["tokens_comprimidos"] == 9  # 3 tokens por doc con el tokenizer falso
    assert d["tiempo_ms"] >= 0.0
    assert d["memoria_kb"] > 0.0


def test_ingestar_sin_documentos_es_400(client: TestClient):
    r = client.post("/api/ingestar", json={"documentos": ["", "   "]})
    assert r.status_code == 400


def test_subir_archivo_txt(client: TestClient):
    contenido = "Linea uno del informe\nLinea dos del informe\n".encode("utf-8")
    r = client.post(
        "/api/subir-archivo",
        files={"archivo": ("informe.txt", contenido, "text/plain")},
        data={"num_steps": "4", "acumular": "true"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["archivo"] == "informe.txt"
    assert d["fragmentos_nuevos"] == 1  # texto corto -> un solo fragmento
    assert d["total_docs"] == 1
    assert d["tokens_comprimidos"] > 0
    assert d["memoria_kb"] > 0.0
    # El fragmento digerido lleva el prefijo con el nombre del archivo.
    import app_neuralese as app_mod

    assert app_mod._MEMORIA_DOCS[0].startswith("[informe.txt]")


def test_subir_archivo_md_vacio_es_400(client: TestClient):
    r = client.post(
        "/api/subir-archivo",
        files={"archivo": ("vacio.md", b"", "text/markdown")},
    )
    assert r.status_code == 400


def test_subir_archivo_sin_texto_legible_es_400(client: TestClient):
    r = client.post(
        "/api/subir-archivo",
        files={"archivo": ("basura.log", b"   \n\n  ", "text/plain")},
    )
    assert r.status_code == 400


def test_indexar_repo_exito(client: TestClient, tmp_path: Path):
    """Repo-Brain: indexa funciones y clases de un repo temporal y reporta métricas."""
    repo = tmp_path / "repo_demo"
    repo.mkdir()
    (repo / "modulo.py").write_text(
        "def helper():\n    return 1\n\n\nclass Demo:\n    pass\n",
        encoding="utf-8",
    )
    r = client.post("/api/indexar-repo", json={"ruta": str(repo), "num_steps": 4})
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["total_docs"] == 2  # 1 función + 1 clase extraídas por el AST
    assert d["tiempo_ms"] >= 0.0
    assert d["memoria_kb"] > 0.0
    import app_neuralese as app_mod

    # La memoria queda poblada con las unidades del repo (formato [CODE:...]).
    assert len(app_mod._MEMORIA_DOCS) == 2
    assert all(doc.startswith("[CODE:") for doc in app_mod._MEMORIA_DOCS)


def test_indexar_repo_ruta_inexistente_es_400(client: TestClient):
    r = client.post("/api/indexar-repo", json={"ruta": "/ruta/que/no/existe"})
    assert r.status_code == 400
    assert "Ruta inválida" in r.json()["detail"]


def test_comparar_antes_de_ingestar_es_400(client: TestClient):
    r = client.post(
        "/api/comparar",
        json={"pregunta": "¿qué falló?", "num_steps": 8, "top_k": 2},
    )
    assert r.status_code == 400


def test_comparar_flujo_completo(client: TestClient):
    docs = [
        "Checkout-Engine crashed ERR_POOL_EXHAUSTED",
        "reaper disabled ConfigMap v8.4",
        "SAT-EU2 packet drop blackout",
    ]
    assert client.post("/api/ingestar", json={"documentos": docs, "num_steps": 4}).status_code == 200

    r = client.post(
        "/api/comparar",
        json={"pregunta": "¿cuál fue la causa raíz?", "num_steps": 4, "top_k": 2},
    )
    assert r.status_code == 200
    d = r.json()

    # Tarjeta destacada: Respuesta Directa
    assert d["respuesta_directa"] == "Respuesta directa de prueba"
    assert d["motor_sintesis"] == "huginn-autonomo"
    assert d["confianza"] == 0.8734
    assert d["ms_sintesis"] >= 0.0

    clasico = d["clasico"]
    assert clasico["tokens"] > 0
    assert clasico["ms"] == 12.5
    assert clasico["colapso_4096"] is False

    neuralese = d["neuralese"]
    assert neuralese["ms"] == 3.2  # round(3.25, 1) usa redondeo a par
    assert neuralese["bucles"] == 4
    # Tokenizer falso: tokens de la pregunta sola.
    assert neuralese["tokens"] == len("¿cuál fue la causa raíz?".split())
    assert len(neuralese["hallazgos"]) == 2
    assert [h["indice"] for h in neuralese["hallazgos"]] == [1, 2]
    assert all(h["texto"] == docs[h["indice"] - 1] for h in neuralese["hallazgos"])

    assert 0.0 <= d["ahorro_tokens_pct"] <= 100.0
    # speedup = clasico_ms / neuralese_ms = 12.5 / 3.25
    assert d["speedup_x"] == pytest.approx(3.8, abs=0.1)


def test_comparar_sin_sintetizar_respuesta_directa_vacia(client: TestClient):
    client.post("/api/ingestar", json={"documentos": ["doc uno"], "num_steps": 4})
    r = client.post(
        "/api/comparar",
        json={"pregunta": "¿qué falló?", "num_steps": 4, "top_k": 2, "sintetizar": False},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["respuesta_directa"] == ""
    assert d["motor_sintesis"] == "ninguno"


def test_comparar_pregunta_vacia_es_400(client: TestClient):
    client.post("/api/ingestar", json={"documentos": ["doc uno"], "num_steps": 4})
    r = client.post(
        "/api/comparar",
        json={"pregunta": "   ", "num_steps": 4, "top_k": 2},
    )
    assert r.status_code == 400


def test_thought_packet_exporta_onp_v1(client: TestClient):
    r = client.post(
        "/api/neuralese/thought-packet",
        json={"etiqueta": "demo", "texto": "causa raiz ERR_POOL_EXHAUSTED", "num_steps": 4},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["protocolo"] == "ONP-v1"
    assert d["etiqueta"] == "demo"
    assert d["dimension"] == DIM
    assert d["peso_bytes"] > 0
    assert isinstance(d["tensor_b64"], str) and d["tensor_b64"]
    # Round-trip: el paquete exportado puede reimportarse como vector normalizado.
    r2 = client.post("/api/neuralese/ingestar-paquete", json={"paquete": d})
    assert r2.status_code == 200
    assert r2.json()["total_docs"] == 1


def test_thought_packet_motor_cargando_es_503(client: TestClient):
    """Sin motor (aún cargando), el paquete debe fallar con 503."""
    import app_neuralese as app_mod

    with patch.object(app_mod, "_MOTOR", None):
        r = client.post(
            "/api/neuralese/thought-packet",
            json={"etiqueta": "x", "texto": "y", "num_steps": 4},
        )
    assert r.status_code == 503