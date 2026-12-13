"""
Demo Rapida Open Neuralese Lab (ONP-v3.0)
Ejecuta en CPU (< 3 segundos, 0 MB VRAM, sin descargar pesos externos):
  1. Calibra un Sustrato Dinamico Vivo en 40 pasos.
  2. Demuestra resolucion exacta In-Domain (CONSENSO_LATENTE_VALIDO).
  3. Demuestra el Triple Blindaje Anti-Alucinacion ante:
     - Sensor clavado/plano (ANOMALIA_ESTATICA_SENSOR_CLAVADO)
     - Ruido aleatorio fuera de cuenca (FUERA_DE_CUENCA_OOD)
"""
import json
import sys
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.buffer_vivo import BufferEstadoVivo
from src.filtro_estabilidad import FiltroOrtogonalOutliers
from src.sustrato_v3_mcp import CodificadorSemillaONPv3, SustratoVivoONPv3
from mcp_neuralese import procesar_mensaje_mcp

def main() -> None:
    torch.manual_seed(42)
    print("=== DEMO RAPIDA ONP-v3.0 (SUSTRATO DINAMICO CONTINUO · 0 MB VRAM) ===\n")

    dim_in, hidden = 12, 64
    acciones = ["REPOSO_NOMINAL", "ALERTA_TERMICA", "ESCALAR_VENTILACION"]
    anclas = torch.zeros(3, hidden)
    anclas[0, :12] = 3.0
    anclas[1, 12:24] = 3.0
    anclas[2, 24:36] = 3.0

    cod = CodificadorSemillaONPv3(dim_in=dim_in, hidden_size=hidden, bottleneck=32)
    x_pos = torch.tensor([
        [2.0, 0.1, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0,  2.0, 0.1, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  2.0, 0.1, 0.0, 0.0],
    ])
    x_neg = torch.randn(8, dim_in) * 0.3
    centroide = anclas.mean(dim=0, keepdim=True)

    opt = torch.optim.Adam(cod.parameters(), lr=2e-2)
    for _ in range(60):
        opt.zero_grad()
        out_neg = cod(x_neg); loss = F.mse_loss(cod(x_pos), anclas) + F.mse_loss(out_neg, centroide.expand_as(out_neg))
        loss.backward()
        opt.step()

    buf = BufferEstadoVivo(hidden_size=hidden, bottleneck_dim=32)
    for idx, acc in enumerate(acciones):
        buf.registrar_unidad(f"clase_{idx}", anclas[idx], {"accion": acc})

    filtro = FiltroOrtogonalOutliers(hidden_size=hidden, rms_objetivo=1.0)
    sustrato = SustratoVivoONPv3(
        modalidad="telemetria_demo",
        dim_in=dim_in,
        hidden_size=hidden,
        acciones=acciones,
        anclas=anclas,
        h_sesion_base=torch.zeros(1, hidden),
        codificador=cod,
        buffer=buf,
        filtro=filtro,
        rms_latente=1.0,
        umbral_sim_cuenca=0.50,
        umbral_energia_min=0.45,
        umbral_energia_max=3.00,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ruta_pt = sustrato.guardar(Path(tmpdir) / "sustrato_demo_v3.pt")

        casos = [
            ("1. Dato Real In-Domain (Alerta Termica)", [0.0, 0.0, 0.0, 0.0, 2.1, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("2. Sensor Clavado/Roto ([99.0] * 12)", [99.0] * dim_in),
            ("3. Ruido Aleatorio Fuera de Cuenca (OOD)", [0.2, -0.2, 0.1, -0.1, 0.15, -0.15, 0.2, -0.2, 0.1, -0.1, 0.2, -0.2]),
        ]
        for titulo, vector in casos:
            resp = procesar_mensaje_mcp({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "neuralese_ejecutar_pensamiento_continuo",
                    "arguments": {"datos_sensor": vector, "ruta_sustrato": str(ruta_pt)},
                },
            })
            datos = json.loads(resp["result"]["content"][0]["text"])
            print(f"[{titulo}]")
            print(f"   Estado: {datos['estado']} | Accion: {datos.get('accion_recomendada', datos.get('tipo_rechazo'))} | Latencia: {datos['latencia_ms']} ms | VRAM: {datos['vram_mb']} MB\n")

if __name__ == "__main__":
    main()