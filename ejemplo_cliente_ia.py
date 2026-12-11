import json
import urllib.request

SERVIDOR = "http://127.0.0.1:8010"

def llamar_api(ruta: str, datos: dict) -> dict:
    req = urllib.request.Request(
        f"{SERVIDOR}{ruta}",
        data=json.dumps(datos).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

if __name__ == "__main__":
    # 1. Agente A convierte un informe secreto en un Paquete de Pensamiento Latente (ONP-v1)
    print("1) Agente A codificando conocimiento a tensor puro (Neuralese)...")
    paquete = llamar_api("/api/neuralese/thought-packet", {
        "etiqueta": "Alerta critica generador G-02",
        "texto": "Backup generator G-02 requires coolant valve inspection every 500 hours to prevent thermal trip.",
        "num_steps": 16,
    })
    print(f"   -> Paquete creado: protocolo={paquete['protocolo']}, peso={paquete['peso_bytes']} bytes (solo ~21 KB)\n")

    # 2. Agente B recibe SOLO ese paquete matemático y lo inyecta en su memoria sin leer el texto
    print("2) Agente B absorbiendo el tensor directamente en su memoria...")
    ingesta = llamar_api("/api/neuralese/ingestar-paquete", {"paquete": paquete})
    print(f"   -> Memoria actualizada: {ingesta['total_docs']} elementos ({ingesta['memoria_kb']} KB)\n")

    # 3. Preguntamos por ese conocimiento recién inyectado
    print("3) Consultando la memoria tras la transferencia telepática...")
    res = llamar_api("/api/comparar", {
        "pregunta": "What maintenance does generator G-02 need?",
        "num_steps": 16,
        "top_k": 2,
        "sintetizar": True,
    })
    print(f"   -> Respuesta: {res['respuesta_directa']}")
    print(f"   -> Tokens usados: {res['neuralese']['tokens']} (Ahorro: {res['ahorro_tokens_pct']}%)")
