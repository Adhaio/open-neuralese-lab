# Especificación del Estándar Open Neuralese Protocol (`ONP-v1` / `ONP-v2` / `ONP-v3`)

## 1. Evolución Arquitectónica del Protocolo
* **`ONP-v1.0` (Contenedor e Indexación AST Zero-VRAM):** Define el formato base `.pt` autodescriptivo con índice incremental por `mtime` (`memoria_viva.pt`) y ejecución offline en **Modo Mapa Dormido (`0 MB VRAM`)**.
* **`ONP-v2.0` (Sonda Agnóstica `LayerProbe`):** Añade `PerfilCapasONP` (`depth_ratio` 12 %–70 %, geometría `RMS` por capa) para descubrir puntos seguros de intervención antes de los *massive activation outliers* (`L5 RMS = 1.2517` vs `L6 RMS = 95.5262` en `Qwen3-14B`).
* **`ONP-v3.0` (Sustrato Dinámico Continuo + Triple Blindaje Anti-Alucinación):** Sustituye los tensores estáticos congelados por un operador vivo condicionado al estado en curso (`BufferEstadoVivo` + `FiltroOrtogonalOutliers` + `BuclePensamientoContinuo` + `PuenteAlineacionHeterogenea`).

## 2. Contrato de Sustrato Vivo `ONP-v3.0` (`SustratoVivoONPv3`)
Un sustrato `ONP-v3.0` serializado (`.pt`, ~31–37 MB en CPU, `0 MB VRAM` en inferencia MCP) contiene:

| Campo | Tipo | Descripción |
| :--- | :--- | :--- |
| `protocol_version` | `str` | `"ONP-v3.0"`. |
| `modalidad` | `str` | Dominio calibrado (`"Telemetria Fisica"`, `"Vision Interfaz"`, etc.). |
| `dim_in` / `hidden_size` | `int` | Dimensión de entrada sensorial y dimensión oculta del modelo (`5120` en `Qwen3-14B`). |
| `anclas` / `h_sesion_base` | `Tensor` | Centroides semánticos nativos de clase y estado base tras `T` ciclos continuos. |
| `codificador_state` | `dict` | Pesos del proyector ligero `CodificadorSemillaONPv3`. |
| `buffer_state` | `dict` | Pesos del `OperadorNegociacionLatente` (atención cruzada en cuello de botella). |
| `filtro_state` | `dict` | Base ortonormal híbrida (`Top-K energía + SVD + QR`) y media de sesión para purga de *outliers*. |
| `umbral_sim_cuenca` / `umbral_energia_min` | `float` | Umbrales calibrados para el doble blindaje OOD. |

## 3. Triple Blindaje Anti-Alucinación (`ABSTENCION_SEGURA`)
Antes de emitir `CONSENSO_LATENTE_VALIDO` por MCP (`neuralese_ejecutar_pensamiento_continuo`), toda consulta atraviesa tres barreras matemáticas:
1. **Filtro de Varianza Mínima y Saturación (`0.066 ms`):** Rechaza entradas `NaN/Inf`, sensores clavados/planos (`var < 1e-6`, `ANOMALIA_ESTATICA_SENSOR_CLAVADO`) o fuera de rango físico (`|x| > 25.0`).
2. **Doble Blindaje Geométrico OOD (`Coseno Centrado + Ratio de Energía`):** Traslada el origen al centroide común \(\mu_{\text{anclas}}\) para eliminar el cono anisotrópico del Transformer y exige simultáneamente alineación angular (`sim_max >= umbral_sim_cuenca`) y energía válida (`umbral_energia_min <= ||v - mu|| / mean(||A - mu||) <= umbral_energia_max`), evitando singularidades `0/0`.
3. **Cortafuegos de Cohesión Interna (`validar_cohesion_latente`):** Verifica que el foco de atención del `OperadorNegociacionLatente` coincida con la clase resuelta por el atractor cuando la confianza geométrica es moderada (`< 0.85`).

## 4. Alineación Heterogénea Multi-Modelo (`PuenteAlineacionHeterogenea`)
Para comunicar modelos de distinta dimensión (`d_emisor -> d_receptor`, ej. `Qwen3-14B [5120d]` \(\leftrightarrow\) `Qwen 4 35B-A3B`), el protocolo define un intérprete geométrico ligero (`proj_directa + bottleneck residual + FiltroOrtogonalOutliers` en destino) calibrable mediante pares de activación sin modificar los pesos base de ningún modelo.