# Roadmap Técnico — Open Neuralese Lab (`ONP`)

## Fase 1: Cimientos y Protocolo `ONP-v1` (Completado · `v0.1-alpha`)
- [x] **Núcleo Elástico (`bfloat16`):** Ejecución adaptable en NVIDIA CUDA, AMD ROCm y Co-Procesador RAM.
- [x] **Bus Multimodal (`0 tokens`):** Adaptadores para Texto/PDF, Telemetría física, Visión y Grafos AST de código (`163` unidades AST en `memoria_viva.pt`).
- [x] **Puente MCP + Modo Mapa Dormido (`0 VRAM`):** Consulta offline del repositorio (`neuralese_buscar_codigo`), auditoría de cartuchos (`neuralese_inspeccionar_cartucho`) y sincronización incremental por `mtime` (`CodificadorZeroVRAM`).
- [x] **Blindaje Legal y Especificación:** Licencia Dual (`AGPL-3.0` + Comercial) y documento `docs/ONP_SPEC.md`.

## Fase 2: Sonda Agnóstica `ONP-v2` (`LayerProbe` + Geometría `RMS`) (Completado · `v0.2-alpha`)
- [x] **Escáner Agnóstico y *Forward Hooks* Adaptativos (`src/layer_probe.py`):** Descubrimiento automático de bloques Transformer (`depth_ratio` 12 %–70 %) y medición de salto de *massive activation outliers* (`L5 RMS = 1.2517` vs `L6 RMS = 95.5262` en `Qwen/Qwen3-14B`).
- [x] **Diagnóstico Científico de Techo Estático:** Verificado en silicio que los cartuchos congelados (`K=1`) tocan techo en `59.4 %` EM (telemetría) y `25.0 %` EM (visión) por *covariate shift* e interferencia con la dinámica de transición del Transformer.

## Fase 3: Sustrato Dinámico Continuo `ONP-v3` (Completado · `v0.3-alpha`)
- [x] **Filtro Ortogonal de Outliers (`src/filtro_estabilidad.py`):** Base ortonormal híbrida (`Top-K energía + SVD + QR`) + clipping `z-score` + `DiagnosticoAtractor` + `DiagnosticoCuencaOOD`.
- [x] **Buffer de Estado Vivo (`src/buffer_vivo.py`):** Micro-operador de negociación dinámica (`OperadorNegociacionLatente`) condicionado al estado activo de sesión + actualización por *momentum* (`EMA`).
- [x] **Bucle de Pensamiento Continuo + Orquestador Multi-Agente (`src/bucle_continuo.py` + `src/orquestador_neuralese.py`):** Ciclos silenciosos en espacio continuo (`L39 -> L0` calibrado a `RMS = 0.02421`) + arquitectura *Perceptor -> Thinkers -> Crítico Latente*.
- [x] **Certificación en Silicio Real (`benchmarks/medir_onp_v3_qwen3_14b.py`):** **`100.0 %` EM (`32/32`)** *out-of-sample* tanto en Telemetría como en Visión, **`0/32` trayectorias tóxicas** y **`100.0 %` (`16/16`) abstención segura OOD**.
- [x] **Puente MCP `v1.3.0` (`src/sustrato_v3_mcp.py` + `mcp_neuralese.py`):** Herramienta `neuralese_ejecutar_pensamiento_continuo` y recurso `onp://estado/sustrato_vivo` ejecutándose en **`< 5 ms` y `0 MB VRAM`** con Triple Blindaje Anti-Alucinación (`62/62` tests en verde).

## Fase 4: Alineación Heterogénea Multi-Escala y `Qwen 4 35B-A3B` (En curso)
- [ ] **Alineación Heterogénea en Vivo contra `Qwen 4 35B-A3B` (`PolyStrata :8080`):** Calibrar `PuenteAlineacionHeterogenea` (`src/puente_heterogeneo.py`) entre `Qwen3-14B` (`5120d`) y los embeddings/estados de `Qwen 4 35B` (`--embeddings` activo) con `0 MB` VRAM en PyTorch.
- [ ] **Supervisión Directa de Cohesión en Entrenamiento (`OperadorNegociacionLatente`):** Incorporar pérdida auxiliar directa sobre los *logits* de atención del operador (`CrossEntropy(scores, y_true)`) para alinear al 100 % atención interna y resolución de salida.
- [ ] **Telemetría de Deriva de Atractores en Producción:** Exportación de métricas periódicas de salud del sustrato vivo para despliegue empresarial y auditoría continua.