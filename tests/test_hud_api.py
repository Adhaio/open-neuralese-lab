"""Tests offline del HUD (app_neuralese.py) con TestClient.

MotorNeuralese se mockea por completo: no se carga ningún modelo ni GPU.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakeTokenizer:
    """Tokenizer falso: cuenta tokens de forma determinista (sin red ni GPU)."""

    def encode(self, texto):
        return list(texto.split())


def _fake_motor() -> MagicMock:
    """Motor falso que responde latencia fija y vectores normalizables."""
    motor = MagicMock()
    motor.tokenizer = _FakeTokenizer()
    motor.pensar_latente.side_effect = lambda texto, num_steps=16: {
        "vector": torch.full((64,), float(len(texto))),
        "latencia_ms": 12.5,
        "bucles": num_steps,
        "tokens_generados": 0,
        "norma_latente": 1.0,
    }
    motor.pensar_multihop.side_effect = lambda consulta, banco, top_k=2, num_steps=16: {
        "indices": list(range(min(top_k, banco.shape[0]))),
        "latencia_ms": 3.25,
        "tokens_generados": 0,
    }
    return motor


@pytest.fixture(autouse=True)
def reset_globals():
    """Aísla el estado global del módulo entre tests (banco latente y memoria)."""
    import app_neuralese as app_mod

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
    # Marcas de la interfaz: ingesta, comparativa y las dos tarjetas.
    for marca in ("id=\"docs\"", "id=\"pregunta\"", "MODO CLÁSICO", "MODO NEURALESE"):
        assert marca in cuerpo


def test_demo_docs(client: TestClient):
    r = client.get("/api/demo-docs")
    assert r.status_code == 200
    docs = r.json()["documentos"]
    assert isinstance(docs, list)
    assert len(docs) >= 2
    assert all(isinstance(d, str) and d.strip() for d in docs)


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


def test_comparar_pregunta_vacia_es_400(client: TestClient):
    client.post("/api/ingestar", json={"documentos": ["doc uno"], "num_steps": 4})
    r = client.post(
        "/api/comparar",
        json={"pregunta": "   ", "num_steps": 4, "top_k": 2},
    )
    assert r.status_code == 400