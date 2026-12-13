from fastapi.testclient import TestClient
import app_neuralese


def test_endpoints_onp_v3_web_y_ui():
    client = TestClient(app_neuralese.app)
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "ONP-v3.0" in r_html.text

    r_est = client.get("/api/onp-v3/estado")
    assert r_est.status_code == 200
    assert r_est.json()["protocolo"] == "ONP-v3.0"

    r_ood = client.post("/api/onp-v3/simular", json={"modalidad": "telemetria", "escenario": "sensor_clavado"})
    if r_ood.status_code == 200:
        assert r_ood.json()["estado"] == "ABSTENCION_SEGURA"


def test_salud_rapida_verifica_sustratos_y_autodiagnostico_cpu(monkeypatch):
    """GET /api/onp-v3/salud-rapida: 100% offline, determinista y en CPU (0 MB VRAM).

    Sin artefactos en artifacts/ (caso por defecto del repo), el endpoint usa un
    sustrato temporal calibrado con semilla fija.
    """
    monkeypatch.setattr(app_neuralese, "SUSTRATO_TEL_DEFAULT", app_neuralese.Path("artifacts/_no_existe_tel_onp_v3.pt"))
    monkeypatch.setattr(app_neuralese, "SUSTRATO_VIS_DEFAULT", app_neuralese.Path("artifacts/_no_existe_vis_onp_v3.pt"))

    client = TestClient(app_neuralese.app)
    r1 = client.get("/api/onp-v3/salud-rapida")
    assert r1.status_code == 200
    p1 = r1.json()
    assert p1["ok"] is True
    assert p1["protocolo"] == "ONP-v3.0"
    assert p1["dispositivo"] == "cpu"
    assert p1["vram_mb"] == 0
    assert p1["sustratos"]["telemetria"]["existe"] is False
    assert p1["sustratos"]["vision"]["existe"] is False
    assert p1["autodiagnostico"]["origen"] == "temporal"

    diag_in = p1["autodiagnostico"]["in_domain"]
    diag_ood = p1["autodiagnostico"]["ood_sensor_clavado"]
    assert diag_in["protocolo"] == "ONP-v3.0"
    assert diag_in["estado"] == "CONSENSO_LATENTE_VALIDO"
    assert diag_in["accion_recomendada"] == "ACCION_NOMINAL"
    assert diag_in["vram_mb"] == 0
    assert diag_ood["estado"] == "ABSTENCION_SEGURA"
    assert diag_ood["tipo_rechazo"] == "ANOMALIA_ESTATICA_SENSOR_CLAVADO"
    assert diag_ood["vram_mb"] == 0

    # resumen legible coherente con el diagnostico in-domain (salvo latencia, que mide tiempo real)
    prefijo = p1["resumen"].split(" | latencia=")[0]
    assert p1["resumen"].startswith("[ONP-v3.0] CONSENSO_LATENTE_VALIDO")
    assert "accion=ACCION_NOMINAL" in p1["resumen"]
    assert diag_in["resumen"].split(" | latencia=")[0] == prefijo

    # determinismo: segunda llamada identical salvo latencias reales
    r2 = client.get("/api/onp-v3/salud-rapida")
    p2 = r2.json()
    assert p2["resumen"].split(" | latencia=")[0] == prefijo
    assert p2["autodiagnostico"]["in_domain"]["accion_recomendada"] == "ACCION_NOMINAL"
    assert p2["autodiagnostico"]["in_domain"]["confianza_cuenca"] == diag_in["confianza_cuenca"]
    assert p2["autodiagnostico"]["ood_sensor_clavado"]["tipo_rechazo"] == "ANOMALIA_ESTATICA_SENSOR_CLAVADO"


def test_salud_rapida_fallback_temporal_si_artefacto_incompatible(monkeypatch):
    """Sustrato ilegible/no ONP-v3.0 -> el endpoint no lanza 500 y cae al sustrato temporal."""

    def _falso_sustrato(_self, _ruta):
        raise ValueError("Artefacto incompatible: se requiere protocol_version='ONP-v3.0'.")

    monkeypatch.setattr(app_neuralese.Path, "exists", lambda _self: True)
    monkeypatch.setattr(app_neuralese.SustratoVivoONPv3, "cargar", classmethod(_falso_sustrato))

    client = TestClient(app_neuralese.app)
    r = client.get("/api/onp-v3/salud-rapida")
    assert r.status_code == 200
    p = r.json()
    assert p["protocolo"] == "ONP-v3.0"
    assert p["sustratos"]["telemetria"]["existe"] is True
    assert p["autodiagnostico"]["origen"] == "temporal"
    assert p["autodiagnostico"]["in_domain"]["estado"] == "CONSENSO_LATENTE_VALIDO"
    assert p["ok"] is True  # el fallback temporal permite autodiagnostico igualmente


def test_autodiagnostico_onp_v3_cpu_con_sustrato_real_en_tmp(monkeypatch, tmp_path):
    """Con un sustrato ONP-v3.0 valido en disco, el endpoint lo carga y lo usa (origen=artifacts)."""
    import torch
    import torch.nn.functional as F
    from src.buffer_vivo import BufferEstadoVivo
    from src.filtro_estabilidad import FiltroOrtogonalOutliers

    torch.manual_seed(77)
    dim_in, hidden = 8, 32
    acciones = ["ACCION_NOMINAL", "ACCION_ALERTA"]
    anclas = torch.zeros(2, hidden)
    anclas[0, :dim_in] = 3.0
    anclas[1, dim_in:2 * dim_in] = 3.0
    from src.sustrato_v3_mcp import CodificadorSemillaONPv3

    cod = CodificadorSemillaONPv3(dim_in=dim_in, hidden_size=hidden, bottleneck=16)
    x_pos = torch.zeros(1, dim_in); x_pos[0, 0] = 2.0
    x_neg = torch.zeros(1, dim_in)
    centroide = anclas.mean(dim=0, keepdim=True)
    opt = torch.optim.Adam(cod.parameters(), lr=2e-2)
    for _ in range(40):
        opt.zero_grad()
        loss = F.mse_loss(cod(x_pos), anclas[0:1]) + F.mse_loss(cod(x_neg), centroide)
        loss.backward()
        opt.step()

    buf = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=16)
    for idx, acc in enumerate(acciones):
        buf.registrar_unidad(f"clase_{idx}", anclas[idx], {"accion": acc})
    sustrato = app_neuralese.SustratoVivoONPv3(
        modalidad="telemetria", dim_in=dim_in, hidden_size=hidden, acciones=acciones,
        anclas=anclas, h_sesion_base=torch.zeros(1, hidden), codificador=cod, buffer=buf,
        filtro=FiltroOrtogonalOutliers(hidden_size=hidden, rms_objetivo=1.0),
        umbral_sim_cuenca=0.50, umbral_energia_min=0.30, umbral_energia_max=3.00,
    )
    ruta_tmp = tmp_path / "sustrato_telemetria_onp_v3.pt"
    sustrato.guardar(ruta_tmp)

    monkeypatch.setattr(app_neuralese, "SUSTRATO_TEL_DEFAULT", ruta_tmp)
    monkeypatch.setattr(app_neuralese, "SUSTRATO_VIS_DEFAULT", tmp_path / "no_existe.pt")
    # La sonda in-domain toma x_in[0]; con dataset real del benchmark se usa construir_dataset_telemetria
    monkeypatch.setattr(app_neuralese, "construir_dataset_telemetria", lambda n=16: (x_pos.clone(), ["sonda"]))

    r = app_neuralese._autodiagnostico_onp_v3_cpu()
    assert r["ok"] is True
    assert r["protocolo"] == "ONP-v3.0"
    assert r["sustratos"]["telemetria"]["existe"] is True
    assert r["sustratos"]["vision"]["existe"] is False
    assert r["autodiagnostico"]["origen"] == "artifacts"
    assert r["autodiagnostico"]["modalidad"] == "telemetria"
    assert r["autodiagnostico"]["in_domain"]["estado"] == "CONSENSO_LATENTE_VALIDO"
    assert r["autodiagnostico"]["in_domain"]["accion_recomendada"] == "ACCION_NOMINAL"
    assert r["autodiagnostico"]["ood_sensor_clavado"]["estado"] == "ABSTENCION_SEGURA"
    assert "CONSENSO_LATENTE_VALIDO" in r["resumen"]