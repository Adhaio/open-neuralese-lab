import json
import torch
import torch.nn.functional as F

from mcp_neuralese import procesar_mensaje_mcp
from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.sustrato_v3_mcp import CodificadorSemillaONPv3, SustratoVivoONPv3

def _crear_sustrato_prueba(tmp_path):
    torch.manual_seed(77)
    dim_in, hidden = 8, 32
    acciones = ["ACCION_NOMINAL", "ACCION_ALERTA"]
    anclas = torch.zeros(2, hidden)
    anclas[0, :8] = 3.0
    anclas[1, 8:16] = 3.0
    h_base = torch.zeros(1, hidden)

    cod = CodificadorSemillaONPv3(dim_in=dim_in, hidden_size=hidden, bottleneck=16)
    x_train = torch.tensor([
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    x_neg = torch.zeros(1, dim_in)
    centroide = anclas.mean(dim=0, keepdim=True)
    opt = torch.optim.Adam(cod.parameters(), lr=2e-2)
    for _ in range(40):
        opt.zero_grad()
        loss = F.mse_loss(cod(x_train), anclas) + F.mse_loss(cod(x_neg), centroide)
        loss.backward()
        opt.step()

    buf = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=16)
    for idx, acc in enumerate(acciones):
        buf.registrar_unidad(f"clase_{idx}", anclas[idx], {"accion": acc})

    filtro = FiltroOrtogonalOutliers(hidden_size=hidden, rms_objetivo=1.0)
    sustrato = SustratoVivoONPv3(
        modalidad="telemetria",
        dim_in=dim_in,
        hidden_size=hidden,
        acciones=acciones,
        anclas=anclas,
        h_sesion_base=h_base,
        codificador=cod,
        buffer=buf,
        filtro=filtro,
        rms_latente=1.0,
        umbral_sim_cuenca=0.50,
        umbral_energia_min=0.30,
        umbral_energia_max=3.00,
    )
    ruta_pt = tmp_path / "sustrato_test_v3.pt"
    sustrato.guardar(ruta_pt)
    return ruta_pt


def test_mcp_pensamiento_continuo_resuelve_in_domain_y_bloquea_ood(tmp_path):
    ruta_pt = _crear_sustrato_prueba(tmp_path)

    # 1. Verificar listado de tools y resources v1.3.0
    res_tools = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    nombres_tools = [t["name"] for t in res_tools["result"]["tools"]]
    assert "neuralese_ejecutar_pensamiento_continuo" in nombres_tools

    res_res = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "onp://estado/sustrato_vivo"}})
    info_res = json.loads(res_res["result"]["contents"][0]["text"])
    assert info_res["protocolo"] == "ONP-v3.0"
    assert info_res["vram_mb"] == 0

    # 2. Llamada valida In-Domain -> CONSENSO_LATENTE_VALIDO
    sensor_valido = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    call_ok = procesar_mensaje_mcp({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "neuralese_ejecutar_pensamiento_continuo",
            "arguments": {
                "datos_sensor": sensor_valido,
                "modalidad": "telemetria",
                "ruta_sustrato": str(ruta_pt),
                "actualizar_memoria": True,
            },
        },
    })
    payload_ok = json.loads(call_ok["result"]["content"][0]["text"])
    assert payload_ok["estado"] == "CONSENSO_LATENTE_VALIDO"
    assert payload_ok["accion_recomendada"] == "ACCION_NOMINAL"
    assert payload_ok["vram_mb"] == 0

    # 3. Llamada OOD / ruido sin energia -> ABSTENCION_SEGURA
    sensor_ood = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    call_ood = procesar_mensaje_mcp({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "neuralese_ejecutar_pensamiento_continuo",
            "arguments": {
                "datos_sensor": sensor_ood,
                "modalidad": "telemetria",
                "ruta_sustrato": str(ruta_pt),
            },
        },
    })
    payload_ood = json.loads(call_ood["result"]["content"][0]["text"])
    assert payload_ood["estado"] == "ABSTENCION_SEGURA"
    assert payload_ood["accion_global"] == "FALLBACK_SEGURO_TEXTO"

def test_mcp_bloquea_sensor_clavado_y_disonancia_interna(tmp_path):
    ruta_pt = _crear_sustrato_prueba(tmp_path)
    call_clavado = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "neuralese_ejecutar_pensamiento_continuo", "arguments": {"datos_sensor": [99.0] * 8, "modalidad": "telemetria", "ruta_sustrato": str(ruta_pt)}}})
    p_clavado = json.loads(call_clavado["result"]["content"][0]["text"])
    assert p_clavado["estado"] == "ABSTENCION_SEGURA"
    assert p_clavado["tipo_rechazo"] == "ANOMALIA_ESTATICA_SENSOR_CLAVADO"
    ok, msg = SustratoVivoONPv3.validar_cohesion_latente({"clase_0": 0.92, "clase_1": 0.08}, clase_predicha_id=1)
    assert ok is False and "DISONANCIA_INTERNA" in msg