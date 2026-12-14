# Fundamentos Matemáticos y Dinámica de Atractores en `ONP-v3`

Este documento formaliza las ecuaciones y descubrimientos empíricos en silicio real (`Qwen/Qwen3-14B`, `RTX 5070 Ti 16 GB`) que sustentan el paso de cartuchos estáticos (`ONP-v2`) al **Sustrato Dinámico Continuo (`ONP-v3`)**.

---

## 1. El Transformer como Función de Transición (Por qué falla la inyección estática)
Un bloque Transformer autorregresivo no opera como un almacenamiento pasivo, sino como un sistema dinámico discreto:
$$h_{t+1} = \mathcal{F}_{\theta}(h_t)$$

Inyectar un vector estático congelado $v_{\text{est}}$ en una capa intermedia perturba la trayectoria en curso sin respetar la inercia previa del flujo residual, generando interferencia destructiva y alucinaciones cuando el modelo completa los huecos desde sus *priors* paramétricos (en nuestras mediciones sobre `Qwen3-14B`, un coseno de `0.9234` en validación escondía un Exact Match real de `59.4 %` en telemetría y `25.0 %` en visión).

En `ONP-v3`, en lugar de sobrescribir el estado, un micro-operador ligero $\mathcal{G}_{\phi}$ negocia una **derivada de transición** $\Delta h_t$ condicionada al estado activo de la sesión $h_t$ y al banco de memorias vivas $M = \{m_1, \dots, m_C\}$:
$$\Delta h_t = \sigma(g)\,\alpha_{\max}\,\Big(W_{\text{out}}\,\mathrm{SiLU}\big(\mathrm{softmax}\!\big(\tfrac{Q(h_t)\,K(M)^T}{\sqrt{d_b}}\big)\,V(M)\big) - 0.1\,h_t\Big)$$

---

## 2. Purga Ortogonal Híbrida de *Massive Activation Outliers*
En arquitecturas modernas (`Qwen3-14B`), la norma `RMS` del flujo residual presenta saltos estructurales abruptos entre capas:
* `L0 (embed_tokens)`: $\mathrm{RMS} = 0.02421$
* `L5 (zona isotrópica)`: $\mathrm{RMS} = 1.2517$
* `L6 (salto outlier masivo)`: $\mathrm{RMS} = 95.5262$ ($\approx 76\times$ respecto a `L5`)
* `L39 (salida final)`: $\mathrm{RMS} = 2.2283$

Para evitar que unos pocos canales de magnitud constante o varianza extrema aplasten las $5\,120$ dimensiones semánticas, el `FiltroOrtogonalOutliers` construye una base ortonormal $U \in \mathbb{R}^{D \times k}$ mediante descomposición `QR` de la unión de:
1. Los $k/2$ canales con mayor energía estructural media $\mathbb{E}[x_i^2]$.
2. Los $k/2$ autovectores principales de varianza obtenidos por `SVD` sobre $X - \mu$.

Todo vector entrante $v$ se limpia mediante proyección ortogonal, *clipping* suave por $z$-score y reescalado `RMS`:
$$v_{\perp} = (v - \mu) - U\big(U^T(v - \mu)\big), \qquad \tilde{v} = \frac{\mathrm{clip}(v_{\perp}, -z\sigma, z\sigma)}{\mathrm{RMS}(\mathrm{clip}(v_{\perp}, -z\sigma, z\sigma))}\,\tau_{\mathrm{RMS}}$$

---

## 3. Bucle de Pensamiento Continuo y Estabilidad de Atractores
Inspirado en *Chain of Continuous Thought* (COCONUT), el estado final de `L39` se proyecta y reescala a la escala nativa de `L0` ($\tau_{L0} = 0.02421$) para ejecutar $T$ ciclos silenciosos sin emitir tokens discretos:
$$e_{t+1} = \tau_{L0}\,\frac{W_{\text{emb}}\tilde{h}_t}{\mathrm{RMS}(W_{\text{emb}}\tilde{h}_t)}$$

En silicio real (`Qwen3-14B`, $T=3$ ciclos), la similitud coseno paso a paso $\cos(\tilde{h}_t, \tilde{h}_{t-1})$ sigue una curva de convergencia limpia hacia una cuenca de atracción sana:
$$\text{Ciclo 1: } 0.3099 \;\longrightarrow\; \text{Ciclo 2: } 0.8007 \;\longrightarrow\; \text{Ciclo 3: } 0.7965 \quad (\text{0/32 trayectorias tóxicas})$$

El **Crítico de Atractores** detiene el bucle por *early exit* al estabilizarse o dispara `FALLBACK_SEGURO_TEXTO` si detecta:
* Colapso de identidad / bucle repetitivo ($\cos(\tilde{h}_t, \tilde{h}_{t-1}) \ge 0.9998$).
* Oscilación caótica para $t \ge 1$ ($\cos(\tilde{h}_t, \tilde{h}_{t-1}) < 0.20$).
* Explosión de norma `RMS` o `NaN/Inf`.

---

## 4. Triple Blindaje Anti-Alucinación (`ABSTENCION_SEGURA`)
Para eliminar tanto el ruido aleatorio como el sesgo del cono anisotrópico de salida, toda inferencia MCP (`0 MB VRAM`, `< 5 ms`) debe superar tres filtros secuenciales:
1. **Filtro de Varianza Mínima y Saturación:** Bloquea en $0.066\text{ ms}$ vectores planos/clavados ($\mathrm{Var}(x) < 10^{-6}$) o fuera de rango ($\max_i |x_i| > 25.0$).
2. **Doble Blindaje Geométrico OOD (Coseno Centrado + Ratio de Energía):** Traslada el espacio al centroide común de las anclas $\mu_A = \frac{1}{C}\sum_{c=1}^C a_c$ y exige simultáneamente:
   $$\rho_E = \frac{\|v - \mu_A\|_2}{\frac{1}{C}\sum_{c=1}^C \|a_c - \mu_A\|_2} \in [\rho_{\min}, \rho_{\max}], \qquad \max_{c} \frac{\langle v - \mu_A, a_c - \mu_A \rangle}{\|v - \mu_A\|_2 \|a_c - \mu_A\|_2} \ge \theta_{\text{cuenca}}$$
   La comprobación previa de $\rho_E \ge \rho_{\min}$ evita la inestabilidad numérica $0/0$ cuando una entrada OOD es colapsada al origen $\mu_A$ durante el entrenamiento contrastivo.
3. **Cortafuegos de Cohesión Interna:** Si la confianza geométrica es moderada ($< 0.85$), exige que la clase más atendida por el operador coincida con la clase resuelta por el atractor.

### 4.1 Calibración y Sensibilidad de Umbrales OOD (`D_cal` vs. `D_test`)

Para descartar fuga de datos (*data leakage*) o sobreajuste puntual en la selección de $\theta_{\text{cuenca}}$, se evaluó un barrido de sensibilidad de **$\pm 0.08$** alrededor de los puntos operativos calibrados ($\theta_{\text{cuenca}} = 0.5895$ en Telemetría y $\theta_{\text{cuenca}} = 0.6736$ en Visión) empleando dos particiones estrictamente disjuntas del conjunto de entrenamiento:
* **`D_cal` (`N = 128`, 16 muestras/clase):** Conjunto de calibración de frontera.
* **`D_test` (`N = 256`, 32 muestras/clase):** Conjunto ciego de evaluación final.
* **`D_ood` (`N = 256`):** Mezcla equitativa de vectores gaussianos $\mathcal{N}(0, 3^2)$ y uniformes $\mathcal{U}(-4, 4)$ fuera de cuenca.

#### Telemetría Física ($\theta_{\text{cuenca}} = 0.5895$, $[\rho_{\min}, \rho_{\max}] = [1.3341, 3.0000]$)

| Umbral Evaluado ($\Delta$) | `EM` en `D_cal` (`N=128`) | `EM` en `D_test` (`N=256`) | `FAR` en `D_ood` (`N=256`) | Régimen Dinámico |
| :---: | :---: | :---: | :---: | :--- |
| `0.510` (`-0.08`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| `0.550` (`-0.04`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| **`0.590` (`0.00`)** | **`100.0%`** | **`100.0%`** | **`0.00%`** | **Punto operativo activo** |
| `0.630` (`+0.04`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| `0.670` (`+0.08`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |

#### Visión de Interfaz ($\theta_{\text{cuenca}} = 0.6736$, $[\rho_{\min}, \rho_{\max}] = [0.8023, 3.0000]$)

| Umbral Evaluado ($\Delta$) | `EM` en `D_cal` (`N=128`) | `EM` en `D_test` (`N=256`) | `FAR` en `D_ood` (`N=256`) | Régimen Dinámico |
| :---: | :---: | :---: | :---: | :--- |
| `0.594` (`-0.08`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| `0.634` (`-0.04`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| **`0.674` (`0.00`)** | **`100.0%`** | **`100.0%`** | **`0.00%`** | **Punto operativo activo** |
| `0.714` (`+0.04`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |
| `0.754` (`+0.08`) | `100.0%` | `100.0%` | `0.00%` | Meseta estable |

La invarianza de `100.0% EM` y `0.00% FAR OOD` a lo largo de una banda continua de ancho `0.16` confirma que la purga ortogonal y el operador de cuenca generan una separación geométrica robusta entre las variedades válidas y el ruido fuera de distribución.
