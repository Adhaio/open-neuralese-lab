import torch
from src.onp_bridge import ONPBridge

def test_onp_bridge_inspeccion_y_seguridad_anti_alucinacion(tmp_path):
    bridge = ONPBridge(polystrata_url="http://127.0.0.1:59999")  # Puerto apagado para test offline

    # 1. Cartucho certificado (>= 0.75) -> INYECCION_LATENTE_DIRECTA
    c_ok = tmp_path / "cartucho_telemetria_v1.pt"
    torch.save({
        "protocol_version": "ONP-v1.0",
        "modalidad": "telemetria",
        "alineacion_coseno": 0.9074,
        "manifest": {"preferred_families": ["huginn-3.5b", "qwen4-35b"]},
        "state_dict": {"w": torch.ones(4, 4).half()},
    }, c_ok)

    info_ok = bridge.inspeccionar_cartucho(c_ok)
    assert info_ok["certificado_onp"] is True
    assert info_ok["modo_operacion"] == "INYECCION_LATENTE_DIRECTA"
    assert info_ok["alineacion_coseno"] == 0.9074

    # 2. Cartucho mal calibrado (< 0.75) -> FALLBACK_SEGURO_TEXTO (cero alucinacion)
    c_malo = tmp_path / "cartucho_roto.pt"
    torch.save({
        "protocol_version": "ONP-v1.0",
        "modalidad": "vision",
        "alineacion_coseno": 0.42,
        "state_dict": {"w": torch.ones(4, 4).half()},
    }, c_malo)

    info_malo = bridge.inspeccionar_cartucho(c_malo)
    assert info_malo["certificado_onp"] is False
    assert info_malo["modo_operacion"] == "FALLBACK_SEGURO_TEXTO"

    # 3. Consulta con memoria_viva en modo offline (0 VRAM)
    mem_pt = tmp_path / "memoria_viva.pt"
    torch.save({
        "protocol_version": "ONP-v1.0",
        "modality": "repo_ast",
        "docs": [
            "[CODE:func] src/layer_probe.py:45 -> sondar_modelo | calls=localizar_bloques_transformer",
            "[CODE:func] src/sync_memoria.py:62 -> sincronizar_memoria_incremental | calls=escanear_py",
        ],
        "banco": torch.randn(2, 64).bfloat16(),
    }, mem_pt)

    res = bridge.consultar_qwen4_con_cartucho("Como funciona sondar_modelo?", mem_pt, top_k=1)
    assert res["ok"] is False  # PolyStrata apagado en test
    assert "sondar_modelo" in res["contexto_comprimido"]
