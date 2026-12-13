import json
from pathlib import Path
from unittest.mock import patch
import torch
import mcp_neuralese


def test_mcp_initialize_y_tools_list():
    resp_init = mcp_neuralese.procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp_init is not None
    assert resp_init["result"]["serverInfo"]["version"] == "1.3.0"

    resp_tools = mcp_neuralese.procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    nombres = {t["name"] for t in resp_tools["result"]["tools"]}
    assert nombres == {
        "neuralese_indexar_repo",
        "neuralese_buscar_codigo",
        "neuralese_inspeccionar_cartucho",
        "neuralese_ejecutar_pensamiento_continuo",
        "neuralese_auditar_salud_sustratos",
    }


def test_mcp_notificacion_sin_id_no_responde():
    resp = mcp_neuralese.procesar_mensaje_mcp({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert resp is None

def test_mcp_inspeccionar_cartucho_valido_e_inexistente(tmp_path: Path):
    cartucho_ok = tmp_path / "cartucho_test.pt"
    torch.save(
        {
            "protocol_version": "ONP-v1.0",
            "modalidad": "telemetria_test",
            "alineacion_coseno": 0.91,
            "embeddings": torch.randn(4, 32),
            "etiquetas": ["a", "b", "c", "d"],
        },
        cartucho_ok,
    )

    resp_ok = mcp_neuralese.procesar_mensaje_mcp(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "neuralese_inspeccionar_cartucho", "arguments": {"ruta_cartucho": str(cartucho_ok)}},
        }
    )
    payload = json.loads(resp_ok["result"]["content"][0]["text"])
    assert payload["modalidad"] == "telemetria_test"
    assert payload["alineacion_coseno"] >= 0.75
    assert payload["certificado_onp"] is True
    assert payload["modo_operacion"] == "INYECCION_LATENTE_DIRECTA"

    resp_err = mcp_neuralese.procesar_mensaje_mcp(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "neuralese_inspeccionar_cartucho", "arguments": {"ruta_cartucho": str(tmp_path / "no_existe.pt")}},
        }
    )
    assert "Error inspeccionando cartucho" in resp_err["result"]["content"][0]["text"]


def test_mcp_indexar_repo_fallback_zero_vram(tmp_path: Path):
    repo_demo = tmp_path / "repo_demo"
    repo_demo.mkdir()
    (repo_demo / "modulo_demo.py").write_text("def calcular_energia_latente(x: float) -> float:\n    return x * 0.5\n", encoding="utf-8")
    memoria_aislada = tmp_path / "memoria_test.pt"

    with patch("mcp_neuralese._post", side_effect=ConnectionRefusedError("Servidor :8010 dormido")):
        resp = mcp_neuralese.procesar_mensaje_mcp(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {"name": "neuralese_indexar_repo", "arguments": {"ruta": str(repo_demo)}},
            },
            memoria_path=memoria_aislada,
        )

    texto = resp["result"]["content"][0]["text"]
    assert "[Modo Zero-VRAM" in texto
    assert memoria_aislada.exists()


def test_mcp_buscar_codigo_modo_mapa_dormido(tmp_path: Path):
    memoria_aislada = tmp_path / "memoria_dormida.pt"
    torch.save(
        {
            "vectores": torch.randn(2, 64),
            "docs": [
                "src/layer_probe.py:L25 | class LayerProbe | Escaner agnostico de profundidad",
                "src/onp_bridge.py:L10 | class ONPBridge | Puente anti-alucinacion",
            ],
            "mtimes": {},
        },
        memoria_aislada,
    )

    with patch("mcp_neuralese._post", side_effect=ConnectionRefusedError("Servidor :8010 dormido")):
        resp = mcp_neuralese.procesar_mensaje_mcp(
            {
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {"name": "neuralese_buscar_codigo", "arguments": {"pregunta": "LayerProbe profundidad", "top_k": 2}},
            },
            memoria_path=memoria_aislada,
        )

    texto = resp["result"]["content"][0]["text"]
    assert "[Modo Mapa Dormido" in texto
    assert "LayerProbe" in texto
