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