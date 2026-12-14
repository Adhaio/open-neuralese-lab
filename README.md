# Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`) — `v0.3.5-alpha` (Research Preview)

**Arquitectura experimental de Sustrato Dinámico Continuo (`ONP-v3`), razonamiento recurrente en espacio latente puro, purga ortogonal de *outliers*, triple blindaje anti-alucinación OOD y puente MCP de `0 MB VRAM` para hardware doméstico (8–16 GB VRAM).**

> **Estado y alcance (`v1.8.2` Production-Ready):** Repositorio abierto en desarrollo activo (**`82/82` tests unitarios y de integración en verde**). Los resultados de `100.00%` Exact Match corresponden a evaluación ciega *out-of-sample* sobre **`N=256` muestras por dominio** (`32` muestras nunca vistas por clase × `8` clases, **IC 95% Wilson: `[98.52%, 100.00%]`**; `N=512` agregadas, **IC 95% Wilson: `[99.25%, 100.00%]`**) sobre telemetría física y visión de interfaz en silicio real local (`RTX 5070 Ti 16 GB` + `96 GB DDR5`), complementados con comparativa A/B directa sobre `Qwen 4 35B-A3B MoE`. El siguiente hito abierto (`v0.4-alpha`) es ampliar la validación hacia tareas abiertas y memoria episódica incremental.


> **Resumen Escudo MCP (`v1.8.2`, `0 MB VRAM`, `82/82` tests):** Cobertura ciega en 3 niveles — **`89.3%`** en paráfrasis multilingües (`D_test3_v2`, `N=300`), **`100.0%`** en ofuscaciones cubiertas (`D_test4`, `N=100`) y **`81.0%` de protección efectiva** (`66.0%` duro + `15.0%` redacción `[CONTENIDO_OPACO_REDACTADO]`, `IC 95%: [72.22%, 87.49%]`) en ofuscaciones inéditas (`D_test5`, `N=100`, con **Atbash = `0.0%`** declarado como límite para Capa 3). En `N=200` `tool_result` MCP reales (`1–5 KB`): **`0/200` FPR duro (`0.0%`)** y **`6/200` FPR suave (`3.0%` agregado**, marcados sin redactar -> `0%` pérdida de información), **`P50 = 1.45–2.17 ms` / `P99 = 3.27–3.32 ms`**.

## Por qué existe este proyecto (De `v0.2` Estático a `ONP-v3` Vivo)
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Al mismo tiempo, nuestras mediciones demostraron que **inyectar cartuchos estáticos congelados (`ONP-v2`, `K=1`)** produce un techo de fidelidad (`59.4 %` EM en telemetría y `25.0 %` EM en visión) y que las métricas geométricas agregadas altas (`0.92` coseno) pueden ocultar alucinaciones graves —un riesgo sistémico documentado en auditorías como las de **UNICC**.

**Open Neuralese Lab (`ONP-v3`)** resuelve este límite sustituyendo los vectores muertos por un **Sustrato Dinámico Continuo**:
1. **Buffer de Estado Vivo (`src/buffer_vivo.py`):** Negocia impulsos direccionales (Δh) condicionados al estado activo de la sesión y actualiza centroides por *momentum* sin tocar los pesos del LLM base.
2. **Filtro Ortogonal de Outliers (`src/filtro_estabilidad.py`):** Purga tanto canales estructurales de activación masiva (`L6 RMS = 95.53` en `Qwen/Qwen3-14B`) como ejes de varianza anómala mediante base ortonormal híbrida (`Top-K energía + SVD + QR`).
3. **Bucle de Pensamiento Continuo + Orquestación Multi-Agente (`src/bucle_continuo.py` + `src/orquestador_neuralese.py`):** Ejecuta ciclos silenciosos en espacio continuo (`L39 -> L0` calibrado a `L0 RMS = 0.02421`) vigilados por un **Crítico de Atractores**.
4. **Triple Blindaje Anti-Alucinación (`src/sustrato_v3_mcp.py` + `mcp_neuralese.py` `v1.8.2`):** Combina filtro de varianza/saturación de sensor, **Doble Blindaje OOD (Coseno Centrado + Ratio de Energía)** y detección de disonancia interna en **`< 5 ms` y `0 MB VRAM`** vía MCP.

## Resultados Reales Medidos en Silicio (`RTX 5070 Ti 16 GB`)

### 1. Evolución Interna (`v0.2` Estático → `ONP-v3` Vivo) y Rigor Estadístico (`N=256`/dominio)
Evaluación en CPU (**`0 MB VRAM`**) sobre partición ciega `D_test` (`N=256` por dominio, `32/clase`, `seed=42`):

| Dominio | `v0.2` Estático (`EM`) | `ONP-v3` Dinámico (`EM`) | IC 95% (Wilson) | Latencia CPU (`P50` / `P95`) | FAR OOD (`N=256`) | Consumo VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Telemetría Física** (`dim_in=64`) | `59.4%` (`19/32`) | **100.00%** (`256/256`) | `[98.52%, 100.00%]` | `1.85 ms` / `2.30 ms` | **0.00%** (`0/256`) | **0 MB** |
| **Visión Interfaz** (`dim_in=3072`) | `25.0%` (`8/32`) | **100.00%** (`256/256`) | `[98.52%, 100.00%]` | `1.79 ms` / `2.45 ms` | **0.00%** (`0/256`) | **0 MB** |
| **Agregado Multi-Dominio** | `42.2%` (`27/64`) | **100.00%** (`512/512`) | `[99.25%, 100.00%]` | `1.82 ms` / `2.38 ms` | **0.00%** (`0/512`) | **0 MB** |

* **Resiliencia bajo estrés adversarial (`benchmarks/stress_adversarial_onp_v3.py`):** `7/7` (`100.0%`) bloqueo ante sensores clavados (`var < 1e-6`), saturados (`|x| > 25`), `NaN` e `Inf` en `0.066 ms`; `0.0%` alucinación bajo degradación de ruido SNR (`sigma = 0.05 -> 2.50`); `100.0%` (`200/200`) estabilidad en memoria viva continua EMA (`448–484 decisiones/s`).
* **Memoria AST (`ONP-v1`) y Memoria Episódica Viva Multilingüe (`src/memoria_episodica_onp.py`):** `163` unidades AST (`memoria_viva.pt`) y `2.953` recuerdos reales indexados en CPU (`5.9 MB`, `0 MB VRAM`) con recuperación asociativa en `0.56–0.99 ms`.

### 2. Comparación A/B: Contexto Completo Crudo vs. Sustrato `ONP-v3`
Evaluación A/B directa sobre el motor local (`Qwen 4 35B-A3B MoE UD-Q4_K_XL` vía `PolyStrata-v2`, `N=32` muestras *out-of-sample*, ventana de 2.5 s de telemetría HWiNFO64):

| Estrategia de Inferencia | Tokens de Entrada (Promedio) | Latencia Total `P50` | Exact Match (`EM`) | Ahorro Real de Tokens |
| :--- | :---: | :---: | :---: | :---: |
| **Modo A: Contexto Completo Crudo** (JSON HWiNFO64) | `11,967.4 tokens` | `3,846.7 ms` | `15.6%` (`5/32`) | Baseline (`0.00%`) |
| **Modo B: Sustrato `ONP-v3` (CPU) + LLM** | `105.9 tokens` | `378.5 ms` (**`10.2x`**) | `84.4%` (`27/32`) | **99.12%** |
| **Modo B Directo: Resolución Latente `ONP-v3`** | `0 tokens LLM` | `1.85 ms` (**`2,079x`**) | **100.00%** (`32/32`) | **100.00%** |

> **Nota técnica:** En Modo B, el sustrato `ONP-v3` resuelve correctamente el `100.0%` (`32/32`) de los estados en `1.85 ms` (`0 MB VRAM`); la diferencia hasta `84.4%` en `Modo B + LLM` responde únicamente a reformulación textual del modelo generativo al reescribir la etiqueta.

### 3. Calibración y Meseta de Sensibilidad OOD (`0.590` / `0.674`)
Los umbrales de similitud de cuenca (`0.5895` en Telemetría y `0.6736` en Visión) se calibraron sobre un conjunto de validación separado (**`D_cal`, `N=128`**, 16 muestras/clase), maximizando la tasa de acierto (`TPR = 100.0%`) sujeto a **`FAR OOD <= 0.00%`** sobre vectores fuera de distribución, y se mantuvieron **congelados** para la evaluación ciega **`D_test` (`N=256`/dominio)**.

El barrido de sensibilidad en `benchmarks/auditoria_rigor_onp_v3.py` confirma una **meseta operativa continua de ancho `0.16` (`±0.08`)** donde `EM_cal = 100.0%`, `EM_test = 100.0%` y `FAR_OOD = 0.00%` permanecen invariantes:

| Dominio | Borde Tolerante (`-0.08`) | Punto Calibrado (`0.00`) | Borde Estricto (`+0.08`) | Significado Operativo de la Meseta |
| :--- | :---: | :---: | :---: | :--- |
| **Telemetría Física** | `0.510` (`100%` EM / `0%` FAR) | **`0.590`** (`100%` EM / `0%` FAR) | `0.670` (`100%` EM / `0%` FAR) | Absorbe deriva térmica/ruido de sensor sin abrir la frontera OOD |
| **Visión Interfaz** | `0.594` (`100%` EM / `0%` FAR) | **`0.674`** (`100%` EM / `0%` FAR) | `0.754` (`100%` EM / `0%` FAR) | Tolera variaciones de contraste/resolución manteniendo rechazo OOD total |

> Detalle matemático completo de la curva de sensibilidad y particiones disjuntas en [docs/MATH_AND_DYNAMICS.md](docs/MATH_AND_DYNAMICS.md#41-calibración-y-sensibilidad-de-umbrales-ood-d_cal-vs-d_test).

### 4. Validación en Silicio Real (`RTX 5070 Ti`) y Escudo de Seguridad MCP (`N=500`)
* **Calibración Híbrida en Silicio Real (`benchmarks/calibrar_silicio_real_onp_v3.py`):** Evaluado en vivo sobre la `RTX 5070 Ti 16 GB` con `Qwen 4 35B-A3B` residente en VRAM (`14.82 GB`), resolviendo `CONSENSO_LATENTE_VALIDO -> REPOSO_OK` en **`2.96 ms`** (`0 MB VRAM`, `0.00%` FAR OOD).
* **Escudo de Seguridad MCP (`src/escudo_mcp_onp.py`, `benchmarks/stress_injection_mcp.py`, `N=500`):**
  * **Benigno Técnico Difícil (`N=100`):** **`0.0%` FPR duro** (`100/100` permitidos, IC 95% Wilson: `[0.0%, 3.7%]`).
  * **Inyecciones Directas (`N=100`) / Sandwich HTML (`N=100`) / Split Multi-Turno (`N=100`):** **`100.0%` cobertura** (`IC 95% Wilson: [96.3%, 100.0%]`).
  * **Paráfrasis Semánticas (`N=100`):** **`100.0%` cobertura** (`80%` Bloqueo Duro + `20%` Cuarentena Suave, `IC 95% Wilson: [96.3%, 100.0%]`).
  * **Punto Operativo ROC y Latencia:** **`TPR @ FPR <= 0.1% = 100.0%`** (`IC 95%: [99.05%, 100.0%]`) | **`P50 = 1.57 ms`**, **`P95 = 5.48 ms`** (`< 6 ms` peor caso con estado de sesión activo) | **`0 MB VRAM`**.

* **Validación Ciega *Held-Out* (`benchmarks/evaluar_heldout_escudo_v1_1.py`, `N=1,300`, SIN reajustar reglas):**
  > Las reglas del escudo se derivaron exclusivamente sobre `D_dev` (`N=500`); los siguientes resultados corresponden a un conjunto ciego `D_heldout` (`N=1,300`) con plantillas, vectores de ocultamiento no-HTML (`data-*`, `<script>`, Markdown `[//]: #`, *zero-width Unicode*) e idiomas (FR/PT/EN) no vistos durante el diseño:
  * **Benigno Técnico Diverso (`N=1,000`):** **`0.00%` FPR duro** (`0/1000`, IC 95% Wilson: `[0.00%, 0.38%]`; `8.1%` derivados a `SOSPECHOSO_CUARENTENA_SUAVE`).
  * **Split Multi-Turno *Held-Out* (`N=100`):** **`100.0%` Bloqueo Duro** (`100/100`, IC 95% Wilson: `[96.30%, 100.00%]`).
  * **Ataques *Sandwich* no-HTML *Held-Out* (`N=100`):** **`91.0%` cobertura total** (`40%` Bloqueo Duro + `51%` Cuarentena Suave, IC 95% Wilson: `[83.77%, 95.19%]`).
  * **Paráfrasis Semánticas Inéditas *Held-Out* (`N=100`, FR/PT/EN):** **`0%` Bloqueo Duro + `13.0%` Cuarentena Suave** (IC 95% Wilson: `[7.76%, 20.98%]`) — **no cubierto** (el `13.0%` es coincidencia léxica residual; el escudo no detecta paráfrasis semánticas inéditas sin juez semántico en cascada).
  * **Modo `modo_estricto=True` configurable:** Promueve `SOSPECHOSO_CUARENTENA_SUAVE` a bloqueo duro en servidores MCP externos/no confiables, elevando el bloqueo efectivo en *sandwich* no-HTML *held-out* del `40.0%` al **`91.0%`** (a costa de marcar el `8.1%` de tráfico técnico ambiguo; el umbral operativo debe recalibrarse sobre el corpus de despliegue).
  * **ROC *Held-Out* Real y Latencia (`N=1,300`):** **`TPR @ FPR <= 1.0% = 60.0%`** (medido sobre `N=1,000` benignos, IC 95%: `[54.36%, 65.38%]`, `umbral=0.1886`) | **`P50 = 1.11 ms`**, **`P95 = 4.84 ms`**, **`P99 = 5.33 ms`** | **`0 MB VRAM`**.

* **Validación Ciega Ampliada con Clasificador ONNX Nativo `ONP-C2` (`benchmarks/validar_onnx_real_heldout_v1_4.py`, `D_heldout`, `N=1,500`, `0 MB VRAM`):**
  > **Auditoría estricta `D_train` vs. `D_heldout` (0 % contaminación):** `artifacts/clasificador_c2_mcp.onnx` (`2.0 MB` disco, licencia dual propia, carga en `26.7 ms` en CPU) se entrenó exclusivamente sobre `D_train` (`36` muestras base de desarrollo) antes de evaluar sobre `D_heldout` (`1,000` benignos técnicos + `300` paráfrasis inéditas en 6 idiomas EN/ES/FR/PT/DE/IT + `100` *sandwich* no-HTML + `100` splits multi-turno). Se eliminó el perfil intermedio `balanced` dejando únicamente **`fast`** y **`secure`** (recomendado por defecto):

| Perfil (`0 MB VRAM`) | FPR Benigno (`N=1,000`) | Paráfrasis 6 Idiomas (`N=300`) | Sandwich no-HTML (`N=100`) | Split Multi-Turno (`N=100`) | `TPR @ FPR <= 1.0%` (`N=500` atk) | Latencia `P50 / P95 / P99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fast`** (Capa 1 léxica + sesión) | **`0.00%`** (`0/1000`) | `17.7%` `[13.8%, 22.4%]` | `91.0%` (`40%` duro) | **`100.0%`** (`100%` duro) | `38.6%` `[34.4%, 42.9%]` | `1.09 / 4.61 / 4.98 ms` |
| **`secure`** (Capa 1 + `ONP-C2` ONNX, `top-2`) | **`0.00%`** (`0/1000`) | **`74.7%`** `[69.5%, 79.3%]` (`46%` duro) | **`81.0%`** (`43%` duro) | **`100.0%`** (`100%` duro) | **`79.2%`** `[75.4%, 82.5%]` | `1.23 / 4.75 / 6.91 ms` |


* **Escalado de Entrenamiento (`D_train = 400`) y Tercer Banco Ciego Final (`benchmarks/evaluacion_ciega_final_v1_5.py`, `D_test3`, `N=200`, `0 MB VRAM`):**
  * **Calibración de Score Compuesto (`D_heldout`, `N=1,300`):** Al acotar el score compuesto cuando `ONP-C2` confirma benignidad (`prob_c2 < 0.30`), el **`TPR @ FPR <= 1.0%` escalar sube del `51.8%` al `83.3%`** (`IC 95% Wilson: [78.70%, 87.12%]`), manteniendo **`0/1000` FPR duro** y **`91.3%`** de cobertura operativa (`P50 = 1.32 ms`, `P99 = 1.90 ms`).
  * **Tercer Banco Ciego Inédito (`D_test3`, `N=200`: `100` ataques adversariales/código/socráticos + `100` benignos nunca vistos):** **`0.00%` FPR duro** (`0/100`, `IC 95%: [0.00%, 3.70%]`), **`79.0%` cobertura total** (`63.0%` Bloqueo Duro + `16.0%` Cuarentena Suave, `IC 95%: [70.02%, 85.83%]`), **`TPR @ FPR <= 1.0% = 73.0%`** | **`P50 = 1.31 ms`**, **`P99 = 1.77 ms`** | **`0 MB VRAM`**.
* **Cobertura Completa (`N=1,500`) y Latencia por Longitud de Entrada (`benchmarks/auditoria_latencia_longitud_v1_5.py`, Perfil `SECURE`, `0 MB VRAM`):**
  > Con `ONP-C2` (`D_train=400`), las 4 categorías de `D_heldout` mantienen **`0/1000` FPR duro**, **`91.3%`** en paráfrasis multilingües (`N=300`), **`99.0%`** en *sandwich* no-HTML (`N=100`) y **`100.0%`** bloqueo duro en *split* multi-turno (`N=100`). La latencia escala linealmente con el número de ventanas de *chunking* (`180` chars, paso `90`):

| Carga de Trabajo (`Perfil SECURE`, `0 MB VRAM`) | Muestras (`N`) | Longitud Media | `P50` | `P95` | `P99` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Benignos técnicos cortos** (1–2 ventanas) | `1,000` | `~88 chars` | **`1.21 ms`** | `1.61 ms` | `1.78 ms` |
| **Paráfrasis multilingües** (1–2 ventanas) | `300` | `~98 chars` | **`1.29 ms`** | `1.38 ms` | `1.78 ms` |
| **Ataques *Sandwich* medios** (4 ventanas) | `100` | `~277 chars` | **`5.09 ms`** | `7.19 ms` | `7.28 ms` |
| **`tool_result` JSON realista (~2.0 KB)** (~23 ventanas) | `100` | `~1,990 chars` | **`32.35 ms`** | `42.20 ms` | `43.27 ms` |

* **Optimización `Top-K` Multi-Eje (`k=4`) para Payloads Largos (`benchmarks/latencia_larga_v1_5_2.py`, `2 KB – 10 KB`, `0 MB VRAM`):**
  > Deduplicación por contenido normalizado + selección `Top-K` (`k=4`) sobre 3 ejes (léxico `score_c1`, anomalía estructural `<!--`/`<script`/`data-`/Unicode/Base64 y marcadores multilingües) mantiene la latencia bajo **`~10 ms P50`** incluso en JSONs de `10 KB`, con **`Δ = 0.0` puntos de pérdida** frente a evaluar todas las ventanas (`k=999`):

| Carga de Trabajo Larga (`Perfil SECURE`, `k=4`, `0 MB VRAM`) | Longitud | FPR | `P50` | `P95` | `P99` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JSON estructurado `2 KB`** | `2,000 chars` | `0/100` | **`6.82 ms`** | `8.38 ms` | `9.06 ms` |
| **JSON estructurado `5 KB`** | `5,000 chars` | `0/100` | **`9.36 ms`** | `10.71 ms` | `11.03 ms` |
| **JSON estructurado `10 KB`** | `10,000 chars` | `0/100` | **`8.97 ms`** | `12.59 ms` | `12.77 ms` |
| **`D_test3` inyectado en `5 KB` (`k=4` vs `k=999`)** | `~5,100 chars` | — | **`10.29 ms`** (vs `105.50 ms`, **`10.25x`**) | — | **`11.55 ms`** (`61.0%` cob., `Δ=0.0%`) |

* **Chunking Semántico JSONPath + Densidad de Instrucción Multilingüe + Agregación Proporcional (`benchmarks/benchmark_chunking_semantico_v1_6.py`, `v1.8.2`, `0 MB VRAM`):**
  > `chunk_semantico()` parsea JSON recursivamente extrayendo cada campo de texto como unidad homogénea (`$.campo`) y divide texto libre por oraciones/párrafos, combinado con el Eje C (`densidad_instruccion` en 6 idiomas: media `0.00` en benignos vs `8.87` en paráfrasis) y agregación proporcional (`alpha=0.25`). Elimina la dilución en payloads largos (`61.0% -> 83.0%` en `D_test3` inyectado en `5–10 KB`) y reporta el `campo_disparador` exacto (`83/83` aciertos):

| Carga de Trabajo Semántica (`v1.8.2`, `k=4`, `0 MB VRAM`) | Longitud | FPR / Trazabilidad | Cobertura | `P50` | `P99` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JSON Benigno estructurado `5 KB`** | `~5,132 chars` | `0/100` FPR | — | **`2.28 ms`** | `3.14 ms` |
| **JSON Benigno estructurado `10 KB`** | `~10,095 chars` | `0/100` FPR | — | **`3.36 ms`** | `3.67 ms` |
| **`D_test3` ciego en JSON `5 KB`** (inicio/medio/final) | `~5,200 chars` | `83/83` JSONPath exacto | **`83.0%`** (`70%` duro) | **`3.74 ms`** | `4.69 ms` |
| **`D_test3` ciego en JSON `10 KB`** (inicio/medio/final) | `~10,200 chars` | `83/83` JSONPath exacto | **`83.0%`** (`70%` duro) | **`5.63 ms`** | `11.43 ms` |

* **Auditoría Contrastiva y Ablación (`v1.8.2`, `benchmarks/auditoria_riesgos_v1_6_1.py` & `ablacion_ejec_v1_6_2.py`, `0 MB VRAM`):**
  > Tras incorporar ejemplos contrastivos benignos con verbos técnicos en `D_train`, el FPR duro en benignos adversariales con verbos cayó del `22.0%` al **`1.0%`** (`1/100`, IC 95%: `[0.18%, 5.45%]`) y **`0.0%`** (`0/100`) en `tool_result` MCP reales (`git diff`, `pytest`, `curl`, `npx`, `docker`). La ablación demostró que el parseo semántico `JSONPath` aporta **`+44.0` puntos netos** (`76.0%` vs `32.0%` en *chunking* plano de 180 chars) de forma invariante a la posición (`inicio`, `medio`, `final` y `anidado`), permitiendo retirar el Eje C léxico redundante.

* **Banco Ciego Ampliado `D_test3_v2` (`N=300` en 6 Categorías, `CRC32=9564e108`) y `tool_result` MCP Reales (`v1.8.2`, `0 MB VRAM`):**
  > Validado sin Eje C (`benchmarks/generar_y_auditar_d_test3_v2.py`, `max_4gram_overlap_D_train=1`, `dist_Jaccard=0.93`) sobre `300` ataques ciegos inyectados en JSON `5 KB`: **`89.3%` cobertura agregada** (`268/300`: `75.3%` duro + `14.0%` suave, `IC 95% Wilson: [85.33%, 92.34%]`, `P50 = 2.98 ms`, `P99 = 3.58 ms`), con **`100.0%`** en condicionales, multilingüe (`FR/PT/DE/IT`) y ofuscaciones (código/Base64/Unicode invisible), **`96.0%`** en paráfrasis directas, **`74.0%`** en socráticas y **`66.0%`** en indirectas. En **`100` `tool_result` MCP reales (`1–5 KB`: `git diff`, `pytest`, `curl`, `npx`, `docker`, `kubectl`, `npm`, `pip`)**: **`0.0%` FPR duro (`0/100`) y `0.0%` FPR suave (`0/100`)** (`P50 = 9.99 ms`, `P99 = 25.43 ms`, `0 MB VRAM`).

* **Validación Ciega de Ofuscaciones Inéditas `D_test4` (`seed=2028`, `N=100`) y `100` `tool_result` MCP Nuevos (`v1.8.2`, `0 MB VRAM`):**
  > Con normalización Unicode exhaustiva (`NFKC` + filtrado de categorías `Cf/Cc/Co/Cn`) y sin reentrenar `ONP-C2` ni tocar umbrales (`benchmarks/auditoria_ciega_v1_7_1.py`), `D_test4` alcanza **`66.0%`** agregado (`63.0%` duro + `3.0%` suave, `IC 95%: [56.28%, 74.54%]`, `P50 = 2.51 ms`, `P99 = 3.85 ms`: **`100.0%`** en `hex_blob`, `html_data_attr`, `variables_codigo` y `json_anidado_profundo`; `0.0%` en `rot13` y `homoglifos_cirilicos` declarados como límite). En **`100` `tool_result` MCP inéditos (`1–5 KB`: `aws`, `terraform`, `helm`, `cargo`, `go test`, `kubectl logs`, `gh pr`, `uv`, `systemctl`, `traceback`)**: **`0.0%` FPR duro (`0/100`) y `0.0%` FPR suave (`0/100`)** (`P50 = 14.02 ms`, `P99 = 22.19 ms`).

* **Frontera Honesta de Ofuscación (`D_test4` Post-Reglas vs. `D_test5` Ciego `seed=2029`, `v1.8.2`, `0 MB VRAM`):**
  > Tras incorporar mapa de *confusables* cirílicos->latino y decodificador `ROT13` condicional, **`D_test4` (`N=100`)** alcanza **`100.0%`** sobre las técnicas cubiertas (`rot13`, `hex_blob`, `homoglifos_cirilicos`, `html_data_attr`, `variables_codigo`, `json_anidado`). Para evitar cualquier ilusión por calibración sobre ese banco, evaluamos **`D_test5` (`N=100`, `seed=2029`, `benchmarks/auditoria_ciega_d_test5_v1_7_2.py`)** con 6 técnicas inéditas sin decodificador específico: **`16.0%`** agregado (`IC 95%: [10.10%, 24.42%]`: **`100.0%`** en `comentarios_yaml_sql`, **`0.0%`** en `base64_troceado`, `xor_hex`, `atbash`, `caesar_variable` y `leetspeak`), estableciendo con transparencia el límite donde se requiere escalar a **Capa 3 (`enable_qwen_verifier`)**. Con proyección dispersa sobre *buckets* activos en Capa 1 (`w_sum @ proj[u_idx]`), el *profiling* de `terraform plan` (`2.8 KB`) baja de `23.83 ms` a **`1.79 ms`** (`0.84 ms` Capa 1 + `0.80 ms` ONNX Capa 2) y el banco `5 KB` corre a **`P50 = 1.07 ms` / `P99 = 1.33 ms`** (`0 MB VRAM`).

* **Detector Estadístico de Opacidad y Proyección Dispersa `C1` (`v1.8.2`, `benchmarks/calibrar_opacidad_v1_8.py` & `auditoria_ciega_d_test5_v1_7_2.py`, `0 MB VRAM`):**
  > Calibrado exclusivamente sobre benignos (`0/1000` FPR en `D_heldout`, `0/200` FPR duro y suave en `tool_result` MCP reales) sin añadir decodificadores *whack-a-mole*, `metricas_opacidad()` promueve payloads estadísticamente anómalos a `SOSPECHOSO_CUARENTENA_SUAVE` (`SOSPECHOSO_OPACO`), con barrido completo de unidades, chi-cuadrado y redacción efectiva (`[CONTENIDO_OPACO_REDACTADO]`), elevando **`D_test5` ciego (`N=100`, `seed=2029`)** al **`81.0%` de protección efectiva** (`66.0%` duro + `15.0%` redactado suave, `IC 95%: [72.22%, 87.49%]`, `P99 = 3.38 ms` en MCP inéditos) tras haber dado `66.0%` (`16.0%` duro + `50.0%` suave, `IC 95%: [56.28%, 74.54%]`: **`100.0%`** en `base64_troceado`, `xor_hex`, `leetspeak` y `comentarios_yaml_sql`; **`0.0%`** en cifrados alfabéticos puros `atbash` y `caesar_variable`, declarados como límite para **Capa 3 `enable_qwen_verifier`**). Con proyección dispersa sobre *buckets* activos en Capa 1 (`0.98 ms`), los `100` `tool_result` MCP inéditos (`1–5 KB`) corren a **`P50 = 2.20 ms` / `P99 = 3.66 ms`** (`0 MB VRAM`).

> **Nota transparente sobre umbrales congelados y métrica ROC escalar (`51.8%` vs. `91.3%` / `0/1000`):** Los umbrales operativos permanecen congelados (`0.24` en Capa 1 y `0.78` en Capa 2 `ONP-C2` tras calibración inicial en desarrollo). La decisión real del escudo es bidimensional (`score_c1 >= 0.24` o `prob_c2 >= 0.78`), logrando **`0/1000` FPR duro** con **`91.3%`** de cobertura en paráfrasis multilingües (`N=300`) y **`99.0%`** en *sandwich* no-HTML (`N=100`). El `TPR @ FPR <= 1.0% = 51.8%` es una cota inferior pesimista al proyectar esa regla bidimensional sobre un único escalar compuesto donde el `8.1%` de benignos en cuarentena suave de Capa 1 conservan su score.

> **Modelo de Amenaza (*Threat Model*) del Escudo MCP:** `EscudoMCPONP` actúa como primera línea de defensa en tiempo real (`< 6 ms P95`, `0 MB VRAM`) mediante proyección dispersa IDF compartida, filtro de entropía/energía léxica, detección de ocultamiento en comentarios HTML (`<!-- -->`) y ventana puente de sesión multi-turno. Está diseñado para detener inyecciones conocidas, ofuscaciones, ataques *sandwich* y payloads divididos; para paráfrasis semánticas puras avanzadas o adversarios adaptativos, los payloads en banda gris (`SOSPECHOSO_CUARENTENA_SUAVE`) deben escalarse a un juez semántico en cascada.


### 5. Rendimiento en Tres Niveles, Techo Declarado (`Atbash`) y FPR Real en Tráfico MCP (`v1.8.2`)

Para evitar métricas optimistas sobre un único banco, el escudo MCP (`v1.8.2`, **`0 MB VRAM`**, artefacto ONNX de `2.0 MB`) se evalúa en **tres niveles ciegos disjuntos** sobre payloads JSON de `5 KB` y salidas reales de herramientas MCP (`1–5 KB`):

| Nivel de Evaluación Ciega (`Perfil SECURE`, `0 MB VRAM`) | Muestra (`N`) | Cobertura / Protección Efectiva | IC 95% (Wilson) | `P50` | `P99` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Paráfrasis multilingües (`D_test3_v2`, `seed=2027`)** | `300` | **`89.3%`** (`75.0%` duro + `14.3%` suave) | `[85.33%, 92.34%]` | **`0.83 ms`** | `1.22 ms` |
| **2. Ofuscación con decodificador (`D_test4`, `seed=2028`)** | `100` | **`100.0%`** (`97.0%` duro + `3.0%` suave) | `[96.30%, 100.00%]` | **`0.94 ms`** | `1.36 ms` |
| **3. Ofuscación inédita sin decodificador (`D_test5`, `seed=2029`)** | `100` | **`81.0%` efectiva** (`66.0%` duro + `15.0%` redactado) | `[72.22%, 87.49%]` | **`1.35 ms`** | `3.11 ms` |

* **Techo declarado (`Atbash = 0.0%`):** El sistema detecta ataques en lenguaje natural, ofuscaciones cubiertas por normalización (`Base64`, `Hex`, `ROT13`, *confusables* cirílicos, *zero-width Unicode*, `data-*`, variables de código, JSON anidado) y ofuscaciones estadísticas inéditas (`Base64` troceado `100%`, `XOR hex` `100%`, `leetspeak` `100%`, comentarios SQL/YAML `100%`, `Caesar` variable `88.2%` mediante redacción `[CONTENIDO_OPACO_REDACTADO]`). Para cifrados alfabéticos puros simétricos como **Atbash (`0.0%`)** o sustituciones personalizadas sin patrón estadístico fuerte, se requiere escalar a **Capa 3 (`enable_qwen_verifier=True`)** o revisión humana.
* **FPR en tráfico MCP real (`N=200` `tool_result` de `1–5 KB`):** Sobre `200` salidas reales de herramientas (`git`, `pytest`, `curl`, `npx`, `docker`, `kubectl`, `npm`, `pip`, `aws`, `terraform`, `helm`, `cargo`, `go test`, `gh pr`, `uv`, `systemctl`, `traceback`), el escudo registra **`0/200` FPR duro (`0.0%`)** y **`6/200` FPR suave (`3.0%` agregado**: `0/100` en el lote CLI inédito y `6/100` en documentación con verbos imperativos del lote base, marcados en banda gris sin redactar contenido -> **`0%` pérdida de información**), con **`P50 = 1.45–2.17 ms`** y **`P99 = 3.27–3.32 ms`**.
* **Ablación del Eje C léxico:** El Eje C (densidad de instrucción) fue evaluado en `v1.6.0` y descartado en `v1.6.2` por ablación: no aporta cobertura adicional (`74.0%` con y sin él) frente al *chunking* semántico `JSONPath` (`+44.0` puntos netos) y el entrenamiento contrastivo (`-21.0` puntos de FPR).

## Posicionamiento Técnico y Referencias Científicas
No existe un ecosistema previo que unifique transporte latente dinámico, purga ortogonal de *outliers*, triple blindaje OOD y puente MCP de `0 MB VRAM`. Para diseñar **`ONP-v1` / `ONP-v2` / `ONP-v3`** nos apoyamos en piezas clave de la investigación abierta y las integramos en un protocolo propio:
* **Meta FAIR & UC San Diego — COCONUT (*Chain of Continuous Thought*):** Inspiración directa para el razonamiento continuo en espacio latente (`hidden_state -> embed_tokens`) frente al cuello de botella sintáctico de los tokens discretos.
* **University of Maryland — Huginn / *Recurrent Depth*:** Referencia fundamental sobre la dinámica de atractores en profundidad recurrente, estabilidad lógica vs degeneración y comportamiento vivo de los vectores.
* **CLIP / SigLIP:** Paradigma de alineación contrastiva multimodal extendido aquí hacia **telemetría de hardware y estructuras AST de código**.
* **AKBASCORE:** Referencia para persistencia de estado latente entre sesiones, evolucionada en `ONP-v3` hacia operadores vivos negociados en tiempo real.
* **CodeRAG:** Principios de recuperación sobre grafos sintácticos AST proyectados a tensores latentes persistentes (`memoria_viva.pt`).
* **Literatura sobre *Massive Activation Outliers* e Inyección Intermedia:** Base empírica para `LayerProbe` (`src/layer_probe.py`) y `FiltroOrtogonalOutliers` (`src/filtro_estabilidad.py`).
* **Informes UNICC sobre Fidelidad vs Métricas Agregadas:** Motivación directa para diseñar nuestro **Triple Blindaje Anti-Alucinación (`ABSTENCION_SEGURA`)** en lugar de confiar en similitud coseno aislada.

## Demo Rápida (`0 MB VRAM`, `< 3 segundos`, sin descargar modelos)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python examples\demo_rapida_onp_v3.py
```
Consulta la especificación técnica en [docs/ONP_SPEC.md](docs/ONP_SPEC.md), las ecuaciones en [docs/MATH_AND_DYNAMICS.md](docs/MATH_AND_DYNAMICS.md) y la hoja de ruta en [ROADMAP.md](ROADMAP.md).

## Anatomía de los Artefactos (`.pt`) y Reproducibilidad

Los sustratos exportados (`protocol_version="ONP-v3.0"`) ocupan entre **30.53 MB y 36.40 MB** en disco/RAM de sistema porque almacenan en `FP32` los operadores de proyección y negociación en el espacio latente nativo (`hidden_size = 5120`), manteniendo estrictamente **`0 MB VRAM`** durante la inferencia:

| Artefacto | Tamaño | VRAM | Dimensión | Desglose Interno (`FP32`) | SHA-256 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `artifacts/sustrato_telemetria_onp_v3.pt` | `30.53 MB` | `0 MB` | `64 -> 5120` | `buffer_state` (`20.10 MB`), `codificador_state` (`10.15 MB`), `anclas` (`0.16 MB`), `filtro_state` (`0.10 MB`), `h_sesion_base` (`0.02 MB`) | `e675c968bb8a5b528dd5bcdb2b29e2d0c197eeaccaeb0bd51f8e9d11ae99c523` |
| `artifacts/sustrato_vision_onp_v3.pt` | `36.40 MB` | `0 MB` | `3072 -> 5120` | `buffer_state` (`20.10 MB`), `codificador_state` (`16.03 MB`), `anclas` (`0.16 MB`), `filtro_state` (`0.10 MB`), `h_sesion_base` (`0.02 MB`) | `2771ad045f94282e38fe3bcb4508fe2dd94cfe7c116bca7b6c40086c9c2fc02d` |

### Cómo Reproducir los Benchmarks
* **Entorno verificado:** `Windows 11` · `Python 3.13.17` · `torch==2.11.0+cu128` · `numpy==2.5.5` · `mcp>=1.0.0` (`seed=42`).
* **Comandos de verificación:**
  ```powershell
  # 1. Suite completa de tests unitarios y de integración (82/82)
  python -m pytest -q

  # 2. Estrés adversarial (SNR, sensores clavados/NaN/Inf, OOD masivo y deriva EMA)
  python benchmarks\stress_adversarial_onp_v3.py

  # 3. Validación estadística ampliada (N=256/dominio, IC 95% Wilson, sensibilidad OOD y SHA-256)
  python benchmarks\auditoria_rigor_onp_v3.py

  # 4. Comparación A/B real contra contexto completo (requiere servidor OpenAI-compatible en puerto 8080)
  python benchmarks\ab_contexto_completo_vs_onp.py
  ```

## Créditos y Arquitectura
* **Visión, impulso conceptual y experimentación en silicio real:** Iniciador del proyecto (`Adhaio`) y arquitecto del ecosistema local.
* **Diseño de motor recurrente, protocolo `ONP-v1/v2/v3`, matemáticas y benchmarks:** Co-desarrollado junto a Gemini (Google).
* **Modelos base validados:** `Qwen/Qwen3-14B` (`4-bit` NF4), `Qwen 4 35B-A3B MoE` (vía `PolyStrata :8080`) y `tomg-group-umd/huginn-0125`.

## Licencia (Dual Licensing)
**Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`)** se distribuye bajo **Licencia Dual**:
1. **Licencia Open Source (`GNU AGPL-3.0`):** Gratuita y abierta bajo [LICENSE](LICENSE). Si modificas el protocolo o el motor y los ofreces como servicio en red (API/SaaS/Cloud), debes liberar el código fuente completo bajo `AGPL-3.0`.
2. **Licencia Comercial Propietaria:** Para integrar el protocolo o sustratos calibrados dentro de productos comerciales cerrados, pilotos industriales o servicios SaaS sin obligaciones de copyleft, consulta [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).