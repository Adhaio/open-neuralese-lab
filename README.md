# Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`) — `v0.3-alpha` (Research Preview)

**Arquitectura experimental de Sustrato Dinámico Continuo (`ONP-v3`), razonamiento recurrente en espacio latente puro, purga ortogonal de *outliers*, doble blindaje anti-alucinación OOD y puente MCP de `0 MB VRAM` para hardware doméstico (8–16 GB VRAM).**

> **Estado del proyecto (`v0.3-alpha`):** Arquitectura experimental y especificación abierta en desarrollo activo (**`62/62` tests unitarios en verde**). Los resultados publicados corresponden a benchmarks controlados en silicio real local (`RTX 5070 Ti 16 GB` + `96 GB DDR5`) y sirven como base de investigación reproducible.

## Por qué existe este proyecto (y el salto de `v0.2` Estático a `ONP-v3` Vivo)
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Al mismo tiempo, nuestras mediciones demostraron que **inyectar cartuchos estáticos congelados (`ONP-v2`, `K=1`)** produce un techo de fidelidad (`59.4 %` EM en telemetría y `25.0 %` EM en visión) porque un Transformer es una **función de transición dinámica**, no un disco duro pasivo.

**Open Neuralese Lab (`ONP-v3`)** resuelve este límite sustituyendo los vectores muertos por un **Sustrato Dinámico Continuo**:
1. **Buffer de Estado Vivo (`src/buffer_vivo.py`):** Negocia impulsos direccionales (\(\Delta h\)) condicionados al estado activo de la sesión y actualiza centroides por *momentum* sin tocar los pesos del LLM base.
2. **Filtro Ortogonal de Outliers (`src/filtro_estabilidad.py`):** Purga tanto canales estructurales de activación masiva (como el salto `L6 RMS = 95.53` en `Qwen/Qwen3-14B`) como ejes de varianza anómala mediante base ortonormal híbrida (`Top-K energía + SVD + QR`).
3. **Bucle de Pensamiento Continuo + Orquestación Multi-Agente (`src/bucle_continuo.py` + `src/orquestador_neuralese.py`):** Ejecuta ciclos silenciosos en espacio continuo (`hidden_state -> embed_tokens` calibrado a `L0 RMS = 0.02421`) vigilados por un **Crítico de Atractores**.
4. **Triple Blindaje Anti-Alucinación (`src/sustrato_v3_mcp.py` + `mcp_neuralese.py` `v1.3.0`):** Combina filtro de varianza/saturación de sensor, **Doble Blindaje OOD (Coseno Centrado + Ratio de Energía)** y detección de disonancia interna en **`< 5 ms` y `0 MB VRAM`** vía MCP.

## Resultados Reales Medidos en Silicio (`RTX 5070 Ti 16 GB`)
* **Comparativa Honesta *Out-of-Sample* (`Qwen/Qwen3-14B` 4-bit, `32/32` muestras nunca vistas, `0 tokens`):**
  * **Telemetría Física:** `59.4 %` EM (`v0.2` estático) \(\rightarrow\) **`100.0 %` EM (`32/32`, `ONP-v3` dinámico)** | `0/32` trayectorias tóxicas | **`100.0 %` (`16/16`) abstención segura ante ruido OOD**.
  * **Visión Interfaz:** `25.0 %` EM (`v0.2` estático) \(\rightarrow\) **`100.0 %` EM (`32/32`, `ONP-v3` dinámico)** | `0/32` trayectorias tóxicas | **`100.0 %` (`16/16`) abstención segura ante ruido OOD**.
* **Puente MCP `v1.3.0` (`neuralese_ejecutar_pensamiento_continuo`, ejecución en CPU):**
  * Inferencia In-Domain (`sustrato_telemetria_onp_v3.pt` / `sustrato_vision_onp_v3.pt`): **`3.0–4.2 ms`**, **`0 MB VRAM`**.
  * Rechazo de sensor clavado / saturado (`ANOMALIA_ESTATICA_SENSOR_CLAVADO`): **`0.066 ms`**, **`0 MB VRAM`**.
* **Memoria AST Persistente (`ONP-v1` · `CodificadorZeroVRAM`):** `163` unidades AST indexadas en `< 0.2 s` y `0 MB VRAM` (Modo Mapa Dormido).

## Inicio Rápido y Tests
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

Consulta la especificación técnica completa en [docs/ONP_SPEC.md](docs/ONP_SPEC.md) y la hoja de ruta en [ROADMAP.md](ROADMAP.md).

## Licencia (Dual Licensing)
**Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`)** se distribuye bajo **Licencia Dual**:
1. **Licencia Open Source (`GNU AGPL-3.0`):** Gratuita y abierta bajo [LICENSE](LICENSE). Si modificas el protocolo o el motor y los ofreces como servicio en red (API/SaaS/Cloud), debes liberar el código fuente completo bajo `AGPL-3.0`.
2. **Licencia Comercial Propietaria:** Para integrar el protocolo o sustratos calibrados dentro de productos comerciales cerrados sin obligaciones de copyleft, consulta [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).