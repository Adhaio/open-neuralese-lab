"use strict";

const $ = (id) => document.getElementById(id);

// ── Panel de telemetría (poll cada 2 s, estilo Strata) ──
const TEL_INTERVAL_MS = 2000;
let stepsEditadoPorUsuario = false;

function pintaBarra(id, pct) {
  const bar = $(id);
  const p = Math.max(0, Math.min(100, Number(pct) || 0));
  bar.style.width = p + "%";
  bar.classList.toggle("hot", p >= 85);
}

function pintaTelemetria(d) {
  // GPU & VRAM
  const gpu = d.gpu || {};
  if (gpu.disponible) {
    $("tel-gpu-nombre").textContent = gpu.nombre || "GPU";
    $("tel-gpu-vram").textContent = `${gpu.vram_usada_gb} / ${gpu.vram_total_gb} GB`;
    pintaBarra("tel-gpu-bar", gpu.vram_pct ?? 0);
  } else {
    $("tel-gpu-nombre").textContent = "Sin GPU — solo CPU";
    $("tel-gpu-vram").textContent = "VRAM no disponible";
    pintaBarra("tel-gpu-bar", 0);
  }
  // CPU & Frecuencia
  const cpu = d.cpu || {};
  $("tel-cpu-pct").textContent = cpu.pct ?? "—";
  $("tel-cpu-det").textContent = `${cpu.mhz ?? "—"} MHz · ${cpu.nucleos ?? "—"} núcleos / ${cpu.hilos ?? "—"} hilos`;
  pintaBarra("tel-cpu-bar", cpu.pct ?? 0);
  // System RAM
  const ram = d.ram || {};
  $("tel-ram").innerHTML = `<b>${ram.usada_gb ?? "—"}</b> / ${ram.total_gb ?? "—"} GB`;
  $("tel-ram-pct").textContent = `${ram.pct ?? "—"} % en uso`;
  pintaBarra("tel-ram-bar", ram.pct ?? 0);
  // Contador Neuralese
  const neu = d.memoria_latente || {};
  const stats = d.ahorro_acumulado || {};
  $("tel-neu-elementos").textContent = neu.elementos ?? 0;
  $("tel-neu-tokens").textContent = stats.tokens_ahorrados ?? 0;
  $("tel-neu-lat").textContent = stats.latencia_ultima_ms ?? 0;
  // Auto-steps: rellena #num-steps con el valor óptimo del hardware (6 en RAM, 16 en GPU…)
  if (typeof d.steps_recomendado === "number" && !stepsEditadoPorUsuario) {
    $("num-steps").value = d.steps_recomendado;
  }
}

async function pollTelemetria() {
  try {
    pintaTelemetria(await apiJson("/api/telemetria-sistema"));
  } catch {
    /* sin servidor todavía: se reintenta en el próximo tick */
  }
}

function setEstado(id, msg, cls = "") {
  const el = $(id);
  el.className = "status " + cls;
  el.textContent = msg;
}

function setBusy(btnId, busy, label) {
  const btn = $(btnId);
  btn.disabled = busy;
  if (busy) {
    btn.dataset.label = btn.dataset.label || btn.textContent;
    btn.innerHTML = `<span class="spinner"></span>${label}`;
  } else if (btn.dataset.label) {
    btn.textContent = btn.dataset.label;
  }
}

async function apiJson(url, opts = {}) {
  const r = await fetch(url, opts);
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
  return d;
}

function pintaMetricasIngesta(d) {
  $("m-docs").textContent = d.total_docs;
  $("m-tokens").textContent = d.tokens_comprimidos;
  $("m-ms").textContent = d.tiempo_ms + " ms";
  $("m-kb").textContent = d.memoria_kb + " KB";
  $("metricas-ingesta").hidden = false;
}

function pintaHardware(hw = {}) {
  const badge = $("hw-badge");
  const gpu = hw.gpu || "desconocido";
  const perfil = hw.perfil || "";
  const esRam = !hw.dispositivo || hw.dispositivo === "cpu" || String(perfil).startsWith("ram");
  if (esRam) {
    badge.className = "badge hw-ram";
    badge.textContent = `🧮 Co-Procesador RAM${perfil ? " · " + perfil : ""}`;
  } else {
    badge.className = "badge hw-gpu";
    badge.textContent = `🚀 GPU · ${perfil || "gpu"}`;
  }
  badge.title = `Hardware: ${gpu} · perfil: ${perfil || "?"}`;
  badge.hidden = false;
}

async function cargarEstado() {
  try {
    const e = await apiJson("/api/estado");
    pintaHardware(e.hardware || {});
    const n = e.documentos_en_memoria;
    const chipMotor = `<span class="chip ${e.listo ? "on" : ""}">Motor: <b>${e.listo ? "listo" : "cargando"}</b></span>`;
    if (n > 0) {
      $("estado-memoria").innerHTML =
        `${chipMotor}<span class="chip on">memoria_viva.pt: <b>${n} docs</b> · ${e.memoria_kb} KB</span>`;
      setEstado("estado-ingesta", `Memoria recuperada del disco (${n} documentos)`, "ok");
    } else {
      $("estado-memoria").innerHTML =
        `${chipMotor}<span class="chip">memoria_viva.pt: <b>vacía</b> — cargando demo…</span>`;
      await cargarDemo();
    }
  } catch (err) {
    $("estado-memoria").innerHTML = `<span class="chip">Error consultando estado: ${err.message}</span>`;
  }
}

async function indexarRepo() {
  const ruta = $("repo-ruta").value.trim();
  if (!ruta) {
    setEstado("estado-repo", "Indica una ruta local de repositorio", "err");
    return;
  }
  setBusy("btn-indexar-repo", true, "Indexando…");
  setEstado("estado-repo", `Indexando ${ruta} en espacio latente…`);
  try {
    const d = await apiJson("/api/indexar-repo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ruta, num_steps: Number($("num-steps").value) || 16 }),
    });
    // Las búsquedas de código en RAM son ultra-rápidas sin síntesis LLM (~0.2s vs ~11s):
    // desmarcamos la redacción de síntesis automáticamente al indexar.
    $("chk-sintetizar").checked = false;
    $("m-repo-unidades").textContent = d.total_docs;
    $("m-repo-ms").textContent = d.tiempo_ms + " ms";
    $("m-repo-kb").textContent = d.memoria_kb + " KB";
    $("metricas-repo").hidden = false;
    setEstado("estado-repo", `Repo-Brain: ${d.total_docs} funciones/clases indexadas`, "ok");
    cargarEstado(); // refresca memoria viva e insignia de hardware
  } catch (e) {
    setEstado("estado-repo", "Error indexando repo: " + e.message, "err");
  } finally {
    setBusy("btn-indexar-repo", false);
  }
}

async function cargarDemo() {
  try {
    const d = await apiJson("/api/demo-docs");
    $("docs").value = d.documentos.join("\n");
    setEstado("estado-ingesta", `${d.documentos.length} documentos de ejemplo cargados`, "ok");
  } catch (e) {
    setEstado("estado-ingesta", "Error cargando demo: " + e.message, "err");
  }
}

async function cargarStress() {
  setEstado("estado-ingesta", "Generando corpus de estrés…");
  try {
    const d = await apiJson("/api/stress-docs");
    $("docs").value = d.documentos.join("\n");
    setEstado(
      "estado-ingesta",
      `${d.documentos.length} documentos de estrés cargados — el modo clásico superará 4096 tokens`,
      "ok"
    );
  } catch (e) {
    setEstado("estado-ingesta", "Error cargando estrés: " + e.message, "err");
  }
}

async function subirArchivo(input) {
  const archivo = input.files && input.files[0];
  if (!archivo) return;
  const fd = new FormData();
  fd.append("archivo", archivo);
  fd.append("num_steps", String(Number($("num-steps").value) || 16));
  fd.append("acumular", "true");
  setEstado("estado-ingesta", `Subiendo y digiriendo «${archivo.name}»…`);
  try {
    const r = await fetch("/api/subir-archivo", { method: "POST", body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
    pintaMetricasIngesta(d);
    setEstado(
      "estado-ingesta",
      `«${d.archivo}» digerido: ${d.fragmentos_nuevos} fragmentos · ${d.total_docs} docs en memoria`,
      "ok"
    );
  } catch (e) {
    setEstado("estado-ingesta", "Error subiendo archivo: " + e.message, "err");
  } finally {
    input.value = ""; // permite volver a subir el mismo archivo
  }
}

async function ingestar() {
  const lineas = $("docs").value.split("\n").filter((l) => l.trim().length > 0);
  if (lineas.length === 0) {
    setEstado("estado-ingesta", "No hay documentos: carga la demo o escribe los tuyos", "err");
    return;
  }
  setBusy("btn-ingesta", true, "Digiriendo en espacio latente…");
  setEstado("estado-ingesta", "Digiriendo en espacio latente…");
  try {
    const d = await apiJson("/api/ingestar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ documentos: lineas, num_steps: Number($("num-steps").value) }),
    });
    pintaMetricasIngesta(d);
    setEstado("estado-ingesta", "Memoria latente lista", "ok");
  } catch (e) {
    setEstado("estado-ingesta", "Error en ingesta: " + e.message, "err");
  } finally {
    setBusy("btn-ingesta", false);
  }
}

async function comparar() {
  const q = $("pregunta").value.trim();
  if (!q) {
    setEstado("estado-comparar", "Escribe una pregunta primero", "err");
    return;
  }
  setBusy("btn-comparar", true, "Ejecutando comparativa…");
  setEstado("estado-comparar", "Calculando ambos modos…");
  $("hallazgos").innerHTML = "";
  try {
    const d = await apiJson("/api/comparar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pregunta: q,
        num_steps: Number($("num-steps").value),
        top_k: Number($("topk").value),
        sintetizar: $("chk-sintetizar").checked,
      }),
    });

    // Tarjeta destacada: Respuesta Directa
    $("card-directa").hidden = false;
    if (d.respuesta_directa) {
      $("res-directa").className = "respuesta";
      $("res-directa").textContent = d.respuesta_directa;
      $("meta-directa").textContent =
        `motor: ${d.motor_sintesis || "—"} · confianza: ${d.confianza ?? "—"} · síntesis: ${d.ms_sintesis ?? "?"} ms`;
    } else {
      $("res-directa").className = "respuesta placeholder";
      $("res-directa").textContent = "El motor no produjo respuesta directa para esta consulta.";
      $("meta-directa").textContent = `confianza: ${d.confianza ?? "—"}`;
    }

    // Tarjeta: Modo Clásico
    const c = d.clasico;
    $("res-clasico").innerHTML = c.colapso_4096
      ? `<span class="badge danger">⚠ COLAPSO &gt;4096</span>
         <div class="line"><b>${c.tokens}</b> tokens superan la ventana de contexto — el modo clásico no puede procesar este corpus</div>`
      : `<div class="line">Tiempo: <b>${c.ms} ms</b></div>
         <div class="line">Tokens leídos: <b>${c.tokens}</b></div>
         <div class="line"><span class="badge good">dentro de ventana (≤4096)</span></div>`;

    // Tarjeta: Modo Neuralese
    const n = d.neuralese;
    $("res-neuralese").innerHTML =
      `<div class="line">Tiempo: <b>${n.ms} ms</b></div>
       <div class="line">Tokens: <b>${n.tokens}</b> (ahorro <b>${d.ahorro_tokens_pct}%</b>)</div>
       <div class="line">Speedup: <b>${d.speedup_x != null ? d.speedup_x + "x" : "∞ (colapso clásico)"}</b>
         · ${n.bucles} bucles latentes</div>`;

    // Hallazgos recuperados
    for (const h of n.hallazgos) {
      const div = document.createElement("div");
      div.className = "finding";
      div.innerHTML = `<span class="idx">#${h.indice}</span>`;
      div.appendChild(document.createTextNode(h.texto));
      $("hallazgos").appendChild(div);
    }
    setEstado("estado-comparar", "Comparativa lista", "ok");
  } catch (e) {
    setEstado("estado-comparar", "Error comparando: " + e.message, "err");
  } finally {
    setBusy("btn-comparar", false);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  $("input-archivo").addEventListener("change", (ev) => subirArchivo(ev.target));
  $("num-steps").addEventListener("input", () => { stepsEditadoPorUsuario = true; });
  pollTelemetria();
  setInterval(pollTelemetria, TEL_INTERVAL_MS);
  cargarEstado();
});