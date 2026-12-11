# Open Neuralese Lab (`ONP-v1`)

**Razonamiento recurrente en espacio latente puro y memoria vectorial persistente para hardware doméstico (8–16 GB VRAM), libre para humanos e IAs.**

## Por qué existe este proyecto
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Obligar a una IA a razonar y comunicarse internamente mediante miles de tokens de texto penaliza al hardware doméstico, dispara la latencia y multiplica el consumo eléctrico y económico.

**Open Neuralese Lab** demuestra sobre una arquitectura recurrente nativa (`Huginn-0125`, 3.5B) que:
1. El razonamiento profundo puede ocurrir en **bucles silenciosos dentro del espacio vectorial (`10.560d`)** sin emitir tokens intermedios.
2. Los documentos (`.pdf`, `.txt`, `.md`, `.csv`, `.log`) se digieren una sola vez en **memoria latente persistente** (`~4 MB` por cada 100 documentos), rompiendo el techo de ventana de contexto clásica (`4.096` tokens) y logrando **hasta 32x de aceleración y >99 % de ahorro de tokens**.
3. Cualquier otro agente de IA puede intercambiar pensamientos comprimidos (`ONP-v1`, `~21 KB` en `float16` base64) mediante API REST sin pasar por texto humano.

## Resultados Reales Medidos (RTX 5070 Ti 16 GB, `bfloat16`)
* **Test Anti-Atajos (deducción lógica de 3 saltos desordenados, 0 tokens generados):**
  * 2 bucles latentes (`27.6 ms`): `58.8 %`
  * 16 bucles latentes (`138.0 ms`): `70.0 %`
  * 24 bucles latentes (`202.1 ms`): `77.5 %`
* **Escala a 100 Documentos (`4.800` tokens):**
  * Modo clásico (prompt en texto): colapsa al superar `4.096` tokens (`RuntimeError`).
  * Modo Neuralese Multi-Hop: **`86.8 ms`**, **`14` tokens (`-99.6 %`)**, **`32.3x` más rápido** que el tope clásico.

## Inicio Rápido
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app_neuralese.py
```
Abre `http://127.0.0.1:8010` en tu navegador.

## Protocolo Abierto IA <-> IA (`ONP-v1`)
* `POST /api/neuralese/thought-packet` — Codifica un texto en un tensor de pensamiento `float16` base64 (`~21 KB`).
* `POST /api/neuralese/ingestar-paquete` — Inyecta un pensamiento latente externo en la memoria viva sin leer texto.
* `POST /api/comparar` — Consulta híbrida en enjambre latente con síntesis directa y métricas en tiempo real.

## Créditos y Arquitectura
* **Visión, impulso conceptual y experimentación en hardware real:** Iniciador del proyecto y arquitecto del ecosistema local.
* **Diseño de motor recurrente, protocolo ONP-v1 y benchmarks:** Co-desarrollado junto a asistencia de IA.
* **Modelo base recurrente:** `tomg-group-umd/huginn-0125` (Universidad de Maryland).
