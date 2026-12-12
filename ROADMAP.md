# Roadmap Técnico — Open Neuralese Lab (`ONP`)

## Fase 1: Cimientos y Protocolo `ONP-v1` (Completado · `v0.1-alpha`)
- [x] **Núcleo Elástico (`bfloat16`):** Ejecución adaptable en NVIDIA CUDA, AMD ROCm y Co-Procesador RAM.
- [x] **Bus Multimodal (`0 tokens`):** Adaptadores para Texto/PDF, Telemetría física, Visión y Grafos AST de código.
- [x] **Puente MCP v1.2.0 + Modo Mapa Dormido (`0 VRAM`):** Consulta offline del repositorio (`neuralese_buscar_codigo`), auditoría de cartuchos (`neuralese_inspeccionar_cartucho`) y sincronización incremental por `mtime` (`CodificadorZeroVRAM` + `memoria_viva.pt`), blindado con tests unitarios (`tests/test_mcp_neuralese.py`).
- [x] **Calibración Contrastiva Híbrida (`> 0.75`):** Cartuchos certificados de Telemetría (`0.9074` val, `5.36 MB`) y Visión (`0.9434` val, `7.35 MB`) con umbral anti-alucinación estricto (`>= 0.75` vs `< 0.75`).
- [x] **Blindaje Legal y Especificación:** Licencia Dual (`AGPL-3.0` + Comercial) y documento `docs/ONP_SPEC.md`.

## Fase 2: Validación Científica y Puente Multi-Modelo (`v0.2-alpha` — En curso)
- [x] **Benchmark de Fidelidad Downstream (`experimento_13_fidelidad_downstream.py`):** Comparativa directa *out-of-sample* entre `ONP-v1` (Capa 0), `ONP-v2` (`LayerProbe` + `InyectorLatenteONP`) y Texto Clásico (`0 tokens` sensoriales). Validada ganancia de **`+20.8 pts`** (`45.8 %` Exact Match, `110.0 %` retención frente a texto) en Visión.
- [x] **Calibración Nativa Multi-Modelo (`ONPBridge` + `CalibradorCartuchos.entrenar_cartucho_qwen4`):** Extracción de embeddings nativos desde **Qwen 4 35B (`PolyStrata :8080`)** con autodetección dimensional, `0 MB` VRAM en PyTorch, exportación `ONP-v2.0` (`benchmarks/calibrar_qwen4_nativo.py`) y tests unitarios (`tests/test_calibrador_qwen4.py`).
- [ ] **Ejecución en Vivo sobre Qwen 4 35B (`PolyStrata :8080` con `--embeddings`):** Certificar `cartucho_telemetria_qwen4_v2.pt` y `cartucho_vision_qwen4_v2.pt` contra el servidor local activo y medir fidelidad cruzada entre Huginn-3.5B y Qwen 4 35B.
- [ ] **Auditoría de Estabilidad y Reproducibilidad:** Scripts de verificación automática de perfil de memoria y latencia para hardware de 8 GB, 12 GB y 16 GB VRAM (`45/45` tests unitarios actuales en verde).

## Fase 3: Arquitectura Profunda `ONP-v2` (`LayerProbe` + Inyección Adaptativa)
- [x] **Escáner Agnóstico y *Forward Hooks* Adaptativos (`LayerProbe` + `InyectorLatenteONP`):** Detección automática de bloques Transformer y ventana de profundidad relativa (`depth_ratio` 12 %–70 %) con escalado `RMS` dinámico por capa y limpieza segura por *context manager* (`tests/test_layer_probe_hooks.py`).
- [ ] **Calibración Específica para Ventana Recurrente (`ONP-v2` Deep-Target):** Entrenar proyectores alineados directamente con los estados ocultos intermedios dentro de `[capa_inicio, capa_corte)` (ajustando `inicio_ratio` para arquitecturas recurrentes como `RavenForCausalLM`) para superar también a Capa 0 en Telemetría física.
- [ ] **Autonegociación de Capa y `KV Cache` en `ONP-v2.0`:** Ampliar el `manifest` del cartucho con el perfil completo de `PerfilCapasONP` (`capa_inicio`, `capa_corte`, `escala_inyeccion_recomendada`) y reutilización de prefijo `KV Cache` para alternar automáticamente entre Capa 0 (`inputs_embeds`) e inyección profunda adaptativa.
