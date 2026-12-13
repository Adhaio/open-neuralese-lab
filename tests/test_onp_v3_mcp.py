import json
from pathlib import Path
import torch
import torch.nn.functional as F

from mcp_neuralese import procesar_mensaje_mcp, auditar_sustrato_salud
from src.sustrato_v3_mcp import SUSTRATO_TEL_DEFAULT, SUSTRATO_VIS_DEFAULT
from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.sustrato_v3_mcp import CodificadorSemillaONPv3, SustratoVivoONPv3, resumir_diagnostico_legible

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

def test_mcp_auditar_salud_sustratos_reporta_metadatos_onp_v3(tmp_path):
    ruta_pt = _crear_sustrato_prueba(tmp_path)

    # La herramienta debe aparecer en tools/list
    res_tools = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    nombres_tools = [t["name"] for t in res_tools["result"]["tools"]]
    assert "neuralese_auditar_salud_sustratos" in nombres_tools

    # Llamada JSON-RPC con ruta explicita -> metadatos completos y 0 MB VRAM
    call = procesar_mensaje_mcp({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "neuralese_auditar_salud_sustratos", "arguments": {"rutas": [str(ruta_pt)]}},
    })
    payload = json.loads(call["result"]["content"][0]["text"])
    assert payload["protocolo"] == "ONP-v3.0"
    assert payload["auditoria"] == "salud_sustratos"
    assert payload["vram_mb"] == 0
    assert len(payload["informes"]) == 1

    informe = payload["informes"][0]
    assert informe["estado"] == "SALUDABLE"
    assert informe["ruta"] == str(ruta_pt)
    assert informe["modalidad"] == "telemetria"
    assert informe["dim_in"] == 8
    assert informe["hidden_size"] == 32
    assert informe["num_acciones"] == 2
    assert informe["acciones"] == ["ACCION_NOMINAL", "ACCION_ALERTA"]
    assert informe["umbrales_ood"] == {"sim_cuenca": 0.50, "energia_min": 0.30, "energia_max": 3.00}
    assert informe["vram_mb"] == 0
    assert payload["resumen"] == {str(ruta_pt): "SALUDABLE"}

def test_auditar_sustrato_salud_ausente_y_protocolo_incompatible(tmp_path):
    ausente = auditar_sustrato_salud(tmp_path / "no_existe_onp_v3.pt")
    assert ausente["estado"] == "AUSENTE"
    assert ausente["vram_mb"] == 0

    ruta_mala = tmp_path / "sustrato_v2.pt"
    torch.save({"protocol_version": "ONP-v2.0", "modalidad": "telemetria"}, ruta_mala)
    incompatible = auditar_sustrato_salud(ruta_mala)
    assert incompatible["estado"] == "INCOMPATIBLE"
    assert incompatible["protocolo"] == "ONP-v2.0"

    # Vía JSON-RPC: mix de rutas ausente + valida, determinista y sin GPU
    ruta_ok = _crear_sustrato_prueba(tmp_path)
    call = procesar_mensaje_mcp({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "neuralese_auditar_salud_sustratos", "arguments": {"rutas": [str(tmp_path / "falta.pt"), str(ruta_ok)]}},
    })
    payload = json.loads(call["result"]["content"][0]["text"])
    assert [i["estado"] for i in payload["informes"]] == ["AUSENTE", "SALUDABLE"]
    assert payload["resumen"] == {str(tmp_path / "falta.pt"): "AUSENTE", str(ruta_ok): "SALUDABLE"}

def test_mcp_auditar_salud_sustratos_por_defecto_cubre_ambas_modalidades():
    # Sin argumento 'rutas' usa los dos sustratos ONP-v3 por defecto (telemetria y vision)
    call = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "neuralese_auditar_salud_sustratos", "arguments": {}}})
    payload = json.loads(call["result"]["content"][0]["text"])
    assert len(payload["informes"]) == 2
    estados = {i["estado"] for i in payload["informes"]}
    assert estados <= {"SALUDABLE", "AUSENTE", "INCOMPATIBLE"}
    rutas = [Path(i["ruta"]) for i in payload["informes"]]
    assert SUSTRATO_TEL_DEFAULT in rutas and SUSTRATO_VIS_DEFAULT in rutas

def test_mcp_bloquea_sensor_clavado_y_disonancia_interna(tmp_path):
    ruta_pt = _crear_sustrato_prueba(tmp_path)
    call_clavado = procesar_mensaje_mcp({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "neuralese_ejecutar_pensamiento_continuo", "arguments": {"datos_sensor": [99.0] * 8, "modalidad": "telemetria", "ruta_sustrato": str(ruta_pt)}}})
    p_clavado = json.loads(call_clavado["result"]["content"][0]["text"])
    assert p_clavado["estado"] == "ABSTENCION_SEGURA"
    assert p_clavado["tipo_rechazo"] == "ANOMALIA_ESTATICA_SENSOR_CLAVADO"
    ok, msg = SustratoVivoONPv3.validar_cohesion_latente({"clase_0": 0.92, "clase_1": 0.08}, clase_predicha_id=1)
    assert ok is False and "DISONANCIA_INTERNA" in msg

def test_resumir_diagnostico_legible_consenso_valido():
    resultado = {
        "protocolo": "ONP-v3.0",
        "estado": "CONSENSO_LATENTE_VALIDO",
        "accion_global": "EMITIR_RESOLUCION_LATENTE",
        "accion_recomendada": "ACCION_NOMINAL",
        "clase_id": 0,
        "confianza_cuenca": 0.923456,
        "latencia_ms": 12.3456,
    }
    resumen = resumir_diagnostico_legible(resultado)
    assert "\n" not in resumen
    assert "CONSENSO_LATENTE_VALIDO" in resumen
    assert "accion=ACCION_NOMINAL" in resumen
    assert "confianza=0.9235" in resumen
    assert "latencia=12.346ms" in resumen

def test_resumir_diagnostico_legible_abstencion_segura():
    resultado = {
        "protocolo": "ONP-v3.0",
        "estado": "ABSTENCION_SEGURA",
        "accion_global": "FALLBACK_SEGURO_TEXTO",
        "tipo_rechazo": "FUERA_DE_CUENCA_OOD",
        "confianza_cuenca": 0.12,
        "latencia_ms": 3.5,
    }
    resumen = resumir_diagnostico_legible(resultado)
    assert "\n" not in resumen
    assert "ABSTENCION_SEGURA" in resumen
    assert "accion=FALLBACK_SEGURO_TEXTO" in resumen
    assert "rechazo=FUERA_DE_CUENCA_OOD" in resumen
    assert "confianza=0.1200" in resumen
    assert "latencia=3.500ms" in resumen

def test_resumir_diagnostico_legible_es_determinista_y_no_muta_entrada():
    resultado = {
        "estado": "ABSTENCION_SEGURA",
        "accion_global": "FALLBACK_SEGURO_TEXTO",
        "tipo_rechazo": "ANOMALIA_ESTATICA_SENSOR_CLAVADO",
        "confianza_cuenca": 0.0,
        "latencia_ms": 0.042,
    }
    snapshot = json.loads(json.dumps(resultado))
    resumenes = [resumir_diagnostico_legible(resultado) for _ in range(5)]
    assert all(r == resumenes[0] for r in resumenes)
    assert "ANOMALIA_ESTATICA_SENSOR_CLAVADO" in resumenes[0]
    assert resultado == snapshot

def test_resumir_diagnostico_legible_estado_desconocido_y_tipo_invalido():
    desconocido = resumir_diagnostico_legible({"estado": "OTRO"})
    assert "OTRO" in desconocido and "confianza=0.0000" in desconocido and "latencia=0.000ms" in desconocido
    try:
        resumir_diagnostico_legible("no soy un dict")  # type: ignore[arg-type]
        assert False, "Se esperaba TypeError"
    except TypeError:
        pass