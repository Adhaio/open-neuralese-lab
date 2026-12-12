# Roadmap Técnico — Open Neuralese Lab (`ONP`)

## Fase 1: Cimientos y Protocolo `ONP-v1` (Completado · `v0.1-alpha`)
- [x] **Núcleo Elástico (`bfloat16`):** Ejecución adaptable en NVIDIA CUDA, AMD ROCm y Co-Procesador RAM.
- [x] **Bus Multimodal (`0 tokens`):** Adaptadores para Texto/PDF, Telemetría física, Visión y Grafos AST de código.
- [x] **Puente MCP + Modo Mapa Dormido (`0 VRAM`):** Consulta offline del repositorio y sincronización incremental por `mtime` (`memoria_viva.pt`).
- [x] **Calibración Contrastiva Híbrida (`> 0.75`):** Cartuchos de Telemetría (`0.8417`) y Visión (`0.9865`) certificados en validación.
- [x] **Blindaje Legal y Especificación:** Licencia Dual (`AGPL-3.0` + Comercial) y documento `docs/ONP_SPEC.md`.

## Fase 2: Validación Científica Rigurosa (`v0.2-alpha` — En curso)
- [ ] **Benchmark de Fidelidad Downstream (`experimento_13_fidelidad_downstream.py`):** Medir tasa de acierto real (*Exact Match* y caída de perplejidad $\Delta\text{PPL}$) cuando el LLM responde tareas complejas usando **exclusivamente** el cartucho inyectado (`0 tokens` de contexto) frente al prompt textual equivalente.
- [ ] **Evaluación Cruzada Multi-Modelo:** Validar proyectores universales (`1024d -> hidden_size`) entre `Huginn-3.5B` y arquitecturas modernas de gran escala (`Qwen 4 35B`).
- [ ] **Auditoría de Estabilidad y Reproducibilidad:** Scripts de verificación automática para hardware de 8 GB, 12 GB y 16 GB VRAM.

## Fase 3: Arquitectura Profunda `ONP-v2` (`CUT3` / Deep Layer Injection)
- [ ] **Inyección en Capas Intermedias (`CUT3` / $H_3$):** Explorar captura de estados ocultos en capa $H_3$, almacenamiento de prefijo `KV Cache` (capas 0–3) e inyección mediante *forward hooks* recalculando únicamente capas $4\dots N$ (inspirado en técnicas documentadas sobre `Qwen 2.5-7B`).
- [ ] **Autonegociación de Capa en `ONP-v2`:** Ampliar el `manifest` del cartucho con `"injection_layer"` y firma de arquitectura para alternar automáticamente entre Capa 0 (`inputs_embeds` universal) y Modo Turbo (`CUT3`) cuando el modelo cliente sea compatible.
