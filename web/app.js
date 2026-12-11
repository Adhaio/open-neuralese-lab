"use strict";

const $ = (id) => document.getElementById(id);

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

async function cargarDemo() {
  try {
    const r = await fetch("/api/demo-docs");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    $("docs").value = d.documentos.join("\n");
    setEstado("estado-ingesta", `${d.documentos.length} documentos de ejemplo cargados`, "ok");
  } catch (e) {
    setEstado("estado-ingesta", "Error cargando demo: " + e.message, "err");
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
    const r = await fetch("/api/ingestar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ documentos: lineas, num_steps: Number($("steps").value) }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);

    $("m-docs").textContent = d.total_docs;
    $("m-tokens").textContent = d.tokens_comprimidos;
    $("m-ms").textContent = d.tiempo_ms + " ms";
    $("m-kb").textContent = d.memoria_kb + " KB";
    $("metricas-ingesta").hidden = false;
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
    const r = await fetch("/api/comparar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pregunta: q,
        num_steps: Number($("steps").value),
        top_k: Number($("topk").value),
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);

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

window.addEventListener("DOMContentLoaded", cargarDemo);