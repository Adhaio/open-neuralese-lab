<p align="center">
  <img src="assets/logo.svg" alt="Adhaio Architecture Logo" width="120" />
</p>

# Open Neuralese Lab

🌐 **[Read in English](README.md)**
Sustrato latente continuo sin consumo de VRAM (`ONP-v3`) y puente de memoria MCP local para GPUs domésticas (8–16 GB VRAM).
En lugar de inyectar JSONs gigantes o miles de tokens de código en la ventana de contexto de un LLM local, `open-neuralese-lab` proyecta telemetría de hardware, estados visuales de interfaz y grafos sintácticos AST en un sustrato latente continuo sobre CPU, reduciendo los tokens de entrada hasta un **100%** y evitando alucinaciones fuera de distribución (OOD).

---

## ¿Por qué Transporte Latente? (Comparativa A/B en Hardware Local)

Comparativa A/B en Hardware Local

Evaluado sobre un modelo local **Qwen 4 35B-A3B MoE** (RTX 5070 Ti 16 GB) con ventanas reales de telemetría:
* **Contexto Crudo JSON:** **11,967.4** tokens, **3,846.7 ms** P50, **15.6%** de acierto.
* **Sustrato ONP-v3 + LLM:** **105.9** tokens (**99.12%** menos), **378.5 ms** P50 (**10.2x más rápido**), **84.4%** de acierto, coincidencia exacta (`27/32`).
* **Resolución Latente Directa:** **0** tokens LLM, **1.85 ms** P50 (**2,079x más rápido**), **100.0%** de acierto, coincidencia exacta (`32/32`)0 MB VRAM.

---

## Arquitectura Principal

1. **Buffer de Estado Vivo(`src/buffer_vivo.py`):** Negocia impulsos direccionales (`Δh`) condicionados a la sesión y actualiza centroides por momentum sin tocar los pesos del LLM.
2. **Purga Ortogonal de Outliers(`src/filtro_estabilidad.py`):** Elimina picos extremos de activación mediante una base ortonormal híbrida (Top-K + SVD + QR).
3. **Bucle Continuo y Triple Blindaje OOD(`src/bucle_continuo.py`):** Ejecuta ciclos silenciosos en espacio latente con rechazo fuera de distribución (`0.00%` FAR a través de `N=512` ejemplos ciegos) y memoria asociativa en CPU (`~5.9 MB` RAM, consulta en `< 1 ms`).

---

## Inicio Rápido (en 3 pasos, 0 MB VRAM)

Clona el repositorio (Adhaio/open-neuralese-lab), crea tu entorno .venv, instala requirements.txt 
```bash
git clone https://github.com/Adhaio/open-neuralese-lab
cd open-neuralese-lab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
ejecuta los tests y la demo rápida:
```bash
python -m pytest -q
python examples/demo_rapida_onp_v3.py
```
Para usarlo en otros proyectos locales sin duplicar código, instálalo en modo editable con:
```bash
pip install -e /RUTA/A/open-neuralese-lab
```

---

## Documentación

* **Especificación del protocolo:** [`docs/ONP_SPEC.md`](docs/ONP_SPEC.md) 
* **Matemáticas:** [`docs/MATH_AND_DYNAMICS.md`](docs/MATH_AND_DYNAMICS.md) 
* **RoadMap:** [`ROADMAP.md`](ROADMAP.md)

---

## Proyecto relacionado

* **[MCP Shield](https://github.com/Adhaio/mcp-shield):** Mira MCP Shield para protección contra prompt injection en `< 2 ms` y **0 MB** VRAM.

---

## Licencia

Licencia Dual (**GNU AGPL-3.0** + **Licencia Comercial** en [`COMMERCIAL_LICENSE.md`])(COMMERCIAL_LICENSE.md).