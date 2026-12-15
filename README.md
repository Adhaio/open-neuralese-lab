<p align="center">
  <img src="assets/logo.svg" alt="Adhaio Architecture Logo" width="120" />
</p>

# Open Neuralese Lab

🌐 **[Leer en Español](README.es.md)**

**Zero-VRAM continuous latent substrate (`ONP-v3`) and local MCP memory bridge for consumer GPUs (8–16 GB VRAM).**

Instead of feeding verbose raw JSON logs or thousands of code tokens into a local LLM context window, `open-neuralese-lab` projects hardware telemetry, UI vision states, and AST code graphs into a continuous latent substrate on CPU—cutting prompt tokens by up to **100%** while preventing out-of-distribution hallucinations.

---

## Why Latent Transport? (A/B Benchmark on Local Hardware)

Evaluated on a local **Qwen 4 35B-A3B MoE** engine (RTX 5070 Ti 16 GB) using out-of-sample HWiNFO64 hardware telemetry windows:

* **Raw Full-Context JSON:** **11,967.4** input tokens, **3,846.7 ms** P50 latency, **15.6%** exact match (`5/32`).
* **ONP-v3 Substrate + LLM:** **105.9** input tokens (**99.12%** token reduction), **378.5 ms** P50 latency (**10.2x faster**), **84.4%** exact match (`27/32`).
* **Direct ONP-v3 Latent Resolution:** **0** LLM tokens, **1.85 ms** P50 latency (**2,079x faster**), **100.0%** exact match (`32/32`), **0 MB** VRAM.

---

## Core Architecture

```mermaid
flowchart LR
    A[Raw Telemetry / AST / UI<br/>~12,000 tokens] --> B[Orthogonal Outlier Filter<br/>Top-K + SVD + QR]
    B --> C[Live State Buffer ONP-v3<br/>Continuous Thought Loop]
    C --> D{Triple OOD Guardrail}
    D -->|In-Distribution| E[Direct Latent Resolution<br/>0 Tokens · 1.85 ms · 0 MB VRAM]
    D -->|Out-of-Distribution| F[Safe Abstention<br/>0.00% FAR]
```

1. **Live State Buffer (`src/buffer_vivo.py`):** Negotiates directional impulses (`Δh`) conditioned on active session state and updates attractor centroids via momentum without modifying base LLM weights.
2. **Orthogonal Outlier Purging (`src/filtro_estabilidad.py`):** Strips massive activation outliers (e.g., Layer 6 RMS spikes in Qwen models) using a hybrid orthonormal basis (Top-K energy + SVD + QR).
3. **Continuous Thought Loop (`src/bucle_continuo.py`):** Runs silent latent reasoning cycles monitored by an attractor critic.
4. **Triple OOD Guardrail & CPU AST Memory (`src/sustrato_v3_mcp.py`, `src/memoria_episodica_onp.py`):** Combines sensor variance checks, centered cosine + energy ratio OOD rejection (`0.00%` FAR across `N=512` blind samples), and associative CPU memory (`~5.9 MB` RAM, `< 1 ms` lookup).

---

## Quick Start (3 Steps, 0 MB VRAM)

```bash
git clone https://github.com/Adhaio/open-neuralese-lab
cd open-neuralese-lab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the test suite and quick demo:

```bash
python -m pytest -q
python examples/demo_rapida_onp_v3.py
```

### Use in Other Local Projects (Editable Install)
Install `open-neuralese-lab` in editable mode from your other Python environments so updates stay synchronized without duplicating files:

```bash
pip install -e /PATH/TO/open-neuralese-lab
```

---

## Documentation & Deep Dives

* **Protocol Specification:** [`docs/ONP_SPEC.md`](docs/ONP_SPEC.md)
* **Mathematical Formulation & Attractor Dynamics:** [`docs/MATH_AND_DYNAMICS.md`](docs/MATH_AND_DYNAMICS.md)
* **Roadmap:** [`ROADMAP.md`](ROADMAP.md)

---

## Related Project
* **[MCP Shield](https://github.com/Adhaio/mcp-shield):** Standalone `< 2 ms`, Zero-VRAM prompt injection firewall for Model Context Protocol (MCP) servers, derived from this architecture.

## License
Dual-licensed under **GNU AGPL-3.0** (free for open-source use) and a **Commercial License** for proprietary closed-source integrations. See [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
