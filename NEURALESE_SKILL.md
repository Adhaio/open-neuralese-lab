# Guía de Uso Rápido: Open Neuralese Engine (`127.0.0.1:8010`)

Si el servidor Neuralese está encendido en `http://127.0.0.1:8010`, cualquier agente (como Claude Code / Qwen4) puede usarlo para localizar código o documentos sin gastar tokens leyendo archivos enteros:

1. **Indexar una carpeta de código (1 sola vez):**
   `POST http://127.0.0` con `{"ruta": "J:\\ruta\\del\\proyecto"}`
2. **Preguntar dónde está algo en <150 ms:**
   `POST http://127.0.0` con `{"pregunta": "Where is X implemented?", "top_k": 3, "sintetizar": false}`
   -> Devuelve `neuralese.hallazgos` con el archivo, la función y el número de línea exacto.
