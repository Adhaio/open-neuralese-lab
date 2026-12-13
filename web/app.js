function pintaHardware(hw) {
  const badge = document.getElementById('hw-badge');
  if (!badge || !hw) return;
  badge.textContent = `${hw.perfil || 'CPU'} · ${hw.dispositivo || 'cpu'}`;
}

function pintaTelemetria(d) {
  if (!d) return;
  const gpuBar = document.getElementById('tel-gpu-bar');
  const cpuBar = document.getElementById('tel-cpu-bar');
  const ramBar = document.getElementById('tel-ram-bar');
  const tokEl = document.getElementById('tel-neu-tokens');
  if (gpuBar && d.gpu) gpuBar.style.width = `${d.gpu.vram_pct || 0}%`;
  if (cpuBar && d.cpu) cpuBar.style.width = `${d.cpu.pct || 0}%`;
  if (ramBar && d.ram) ramBar.style.width = `${d.ram.pct || 0}%`;
  if (tokEl && d.ahorro_acumulado) tokEl.textContent = String(d.ahorro_acumulado.tokens_ahorrados || 0);
  if (d.gpu && d.gpu.disponible) {
    const badge = document.getElementById('hw-badge');
    if (badge) badge.textContent = `${d.gpu.nombre} · ${d.gpu.vram_usada_gb}/${d.gpu.vram_total_gb} GB`;
  }
}

async function pollTelemetria() {
  try {
    const r = await fetch('/api/telemetria-sistema');
    if (r.ok) pintaTelemetria(await r.json());
  } catch (e) {}
}

async function cargarEstado() {
  try {
    const r = await fetch('/api/estado');
    if (!r.ok) return;
    const d = await r.json();
    const est = document.getElementById('estado-memoria');
    if (est) est.textContent = `Memoria: ${d.documentos_en_memoria || 0} docs (${d.memoria_kb || 0} KB)`;
    if (d.hardware) pintaHardware(d.hardware);
  } catch (e) {}
}

async function ingestarDocs() {
  const raw = document.getElementById('docs').value.trim();
  const docs = raw ? raw.split('\n').filter(Boolean) : [];
  const num_steps = Number(document.getElementById('num-steps').value || 16);
  const r = await fetch('/api/ingestar', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ documentos: docs, num_steps, acumular: false })
  });
  if (r.ok) await cargarEstado();
}

async function cargarStress() {
  const r1 = await fetch('/api/stress-docs');
  const { documentos } = await r1.json();
  document.getElementById('docs').value = documentos.join('\n');
  await fetch('/api/ingestar', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ documentos, num_steps: 12, acumular: false })
  });
  await cargarEstado();
}

async function subirArchivo() {
  const inp = document.getElementById('input-archivo');
  if (!inp || !inp.files || !inp.files[0]) return;
  const fd = new FormData();
  fd.append('archivo', inp.files[0]);
  fd.append('num_steps', document.getElementById('num-steps').value || '16');
  const r = await fetch('/api/subir-archivo', { method: 'POST', body: fd });
  if (r.ok) await cargarEstado();
}

async function indexarRepo() {
  const ruta = document.getElementById('repo-ruta').value || '.';
  const r = await fetch('/api/indexar-repo', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ruta })
  });
  if (r.ok) await cargarEstado();
}

async function consultarComparar() {
  const pregunta = document.getElementById('pregunta').value;
  const num_steps = Number(document.getElementById('num-steps').value || 16);
  const sintetizar = Boolean(document.getElementById('chk-sintetizar').checked);
  const r = await fetch('/api/comparar', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pregunta, num_steps, top_k: 3, sintetizar })
  });
  const d = await r.json();
  if (d.respuesta_directa !== undefined) {
    document.getElementById('texto-directa').textContent = d.respuesta_directa || '(Síntesis desactivada)';
  }
  document.getElementById('out-clasico').textContent = JSON.stringify(d.clasico || d, null, 2);
  document.getElementById('out-neuralese').textContent = JSON.stringify(d.neuralese || d, null, 2);
  await pollTelemetria();
}

async function simularONPv3(escenario) {
  const modalidad = document.getElementById('v3-modalidad').value;
  const badge = document.getElementById('v3-badge-estado');
  badge.textContent = 'EJECUTANDO...';
  try {
    const r = await fetch('/api/onp-v3/simular', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modalidad, escenario })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Error en simulación ONP-v3');
    const ok = d.estado === 'CONSENSO_LATENTE_VALIDO';
    badge.textContent = d.estado;
    badge.style.color = ok ? '#34d399' : '#fbbf24';
    document.getElementById('v3-accion').textContent = ok ? d.accion_recomendada : (d.tipo_rechazo || d.accion_global);
    document.getElementById('v3-conf').textContent = Number(d.confianza_cuenca ?? 0).toFixed(4);
    document.getElementById('v3-energia').textContent = Number(d.ratio_energia ?? 0).toFixed(3);
    document.getElementById('v3-lat').textContent = `${d.latencia_ms} ms · ${d.vram_mb} MB`;
    document.getElementById('v3-json').textContent = JSON.stringify(d, null, 2);
  } catch (err) {
    badge.textContent = 'ERROR';
    document.getElementById('v3-json').textContent = String(err);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  cargarEstado();
  pollTelemetria();
  setInterval(pollTelemetria, 5000);
});