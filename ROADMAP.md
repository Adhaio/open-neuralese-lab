# Cápsula de Continuidad: Open Neuralese Lab (`ONP-v1`)

## Mensaje de arranque para la próxima sesión (copia y pega esto al empezar):
"Seguimos con Open Neuralese Lab (`J:\neuralese_lab`, repo privado `Adhaio/open-neuralese-lab`).
Tenemos 30/30 tests en verde: motor elástico (NVIDIA / AMD ROCm / Co-Procesador RAM en bfloat16), 4 adaptadores multimodales (Texto/PDF, Telemetría `input_embeds` 0 tokens, Repo-Brain AST y Visión), HUD con monitor en vivo estilo Strata, Agente Autónomo (`AgenteNeuralese`), puente MCP con Modo Mapa Dormido (0 VRAM), Hooks de ECC y nuestro primer cartucho calibrado (`artifacts/cartucho_telemetria_v1.pt`).
Mantengamos el tono directo, compañero, práctico y revolucionario (cero relleno, paso a paso claro)."

## Siguientes Retos de Calibración (Pre-Lanzamiento Público)
1. **Sincronización Incremental Real de `memoria_viva.pt`:** Al despertar Neuralese, re-codificar solo los archivos cuyo `mtime` cambió desde la última sesión y actualizar los tensores en el archivo `.pt`.
2. **Calibración Profunda de Cartuchos (`Telemetría` y `Visión`):** Entrenar los cartuchos con un dataset más amplio para subir la alineación coseno por encima de `0.75` y empaquetarlos listos para compartir.
3. **Banco de Tortura con PDFs largos (>100 págs) y Repositorios grandes (>1.000 funciones):** Medir *Recall@K* y latencia p50/p99 antes de abrir el repositorio al público.
