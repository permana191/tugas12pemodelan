const SCHEMAS = {
  binomial: [
    { key: "n", label: "Jumlah Percobaan (n)", val: 4, step: "1" },
    { key: "p", label: "Probabilitas Sukses (p)", val: 0.3, step: "0.01" },
    { key: "x", label: "Target Kejadian (x)", val: 2, step: "1" }
  ],
  geometrik: [
    { key: "p", label: "Probabilitas Sukses (p)", val: 0.3, step: "0.01" },
    { key: "x", label: "Percobaan ke-x", val: 3, step: "1" }
  ],
  hypergeometrik: [
    { key: "N", label: "Populasi (N)", val: 20, step: "1" },
    { key: "S", label: "Sukses di Populasi (S)", val: 8, step: "1" },
    { key: "n", label: "Jumlah Sampel (n)", val: 5, step: "1" },
    { key: "x", label: "Sukses di Sampel (x)", val: 3, step: "1" }
  ],
  poisson: [
    { key: "lambda", label: "Rata-rata (λ / μ)", val: 5, step: "0.1" },
    { key: "x", label: "Jumlah Kejadian (x)", val: 2, step: "1" }
  ],
  uniform: [
    { key: "a", label: "Batas Bawah (a)", val: 70, step: "1" },
    { key: "b", label: "Batas Atas (b)", val: 90, step: "1" },
    { key: "x", label: "Nilai Uji (x)", val: 85, step: "1" }
  ],
  normal: [
    { key: "mu", label: "Rata-rata (μ)", val: 4200, step: "1" },
    { key: "sigma", label: "Standar Deviasi (σ)", val: 225, step: "1" },
    { key: "x", label: "Nilai Observasi (x)", val: 4600, step: "1" }
  ],
  gamma: [
    { key: "alpha", label: "Shape (α)", val: 2, step: "0.1" },
    { key: "beta", label: "Scale (β)", val: 2, step: "0.1" },
    { key: "x", label: "Nilai Uji (x)", val: 3, step: "0.1" }
  ],
  beta: [
    { key: "alpha", label: "Alpha (α)", val: 2, step: "0.1" },
    { key: "beta", label: "Beta (β)", val: 5, step: "0.1" },
    { key: "x", label: "Nilai Uji (0–1)", val: 0.3, step: "0.05" }
  ]
};

let currentDist = "binomial";
let lastResult = null;
let lastParams = {};
let primaryChart, cdfChart, simChart;
let stepTimer = null;
let simTimer = null;
let stageTimer = null;

function renderInputs(dist) {
  const container = document.getElementById("dynamic-inputs");
  container.innerHTML = SCHEMAS[dist].map(f => `
    <div class="field">
      <label for="inp-${f.key}">${f.label}</label>
      <input id="inp-${f.key}" name="${f.key}" type="number" step="${f.step}" value="${f.val}" required />
    </div>
  `).join("");
}

function getParams() {
  const params = {};
  SCHEMAS[currentDist].forEach(f => {
    params[f.key] = document.getElementById(`inp-${f.key}`).value;
  });
  return params;
}

async function runCalculation() {
  lastParams = getParams();
  const res = await fetch("/api/calculate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ distribution: currentDist, params: lastParams, n_sim: 1000 })
  });
  const data = await res.json();
  if (data.error) return alert(data.error);
  lastResult = data;

  document.getElementById("dist-category").textContent = data.category;
  document.getElementById("dist-title").textContent = data.title;
  document.getElementById("formula-banner").innerHTML = `$$${data.formula_latex}$$`;
  document.getElementById("kpi-mean").textContent = data.mean;
  document.getElementById("kpi-var").textContent = data.variance;
  document.getElementById("kpi-std").textContent = data.std;

  document.getElementById("prob-results").innerHTML = Object.entries(data.probabilities)
    .map(([k, v]) => `<div class="prob-item"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");

  playStageAnimation(data, lastParams);
  renderStepsAnimated(data.steps);
  renderCharts(data.chart);
  animateSimulation(data.simulation);

  if (window.MathJax) MathJax.typesetPromise();
}

/* ============ ANIMASI VISUAL SEPERTI VIDEO ============ */
function playStageAnimation(data, params) {
  clearInterval(stageTimer);
  const canvas = document.getElementById("stageCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const formulaEl = document.getElementById("stage-formula");
  const captionEl = document.getElementById("stage-caption");

  const labels = data.chart.labels;
  const vals = data.chart.primary;
  const maxVal = Math.max(...vals, 0.0001);
  const targetIdx = data.chart.target_idx !== undefined ? data.chart.target_idx : Math.floor(labels.length / 2);

  // Buat pola titik sukses/gagal (maks 6 baris agar rapi seperti video)
  const nDots = Math.min(8, Math.max(4, parseInt(params.n || 5)));
  const kSuccess = Math.min(nDots, Math.max(1, parseInt(params.x || 2)));
  const rows = [];
  for (let r = 0; r < 6; r++) {
    const row = Array.from({ length: nDots }, (_, c) => (c < kSuccess ? 1 : 0));
    // acak posisi titik supaya tampak seperti kombinasi berbeda
    for (let i = row.length - 1; i > 0; i--) {
      const j = (r * 3 + i * 7) % (i + 1);
      [row[i], row[j]] = [row[j], row[i]];
    }
    rows.push(row);
  }

  let frame = 0;
  const totalFrames = 24;

  // Rumus warna di atas kanvas
  const firstProbKey = Object.keys(data.probabilities)[0] || "P(X)";
  const firstProbVal = data.probabilities[firstProbKey];
  formulaEl.innerHTML = `<span style="color:#f8fafc">${firstProbKey}</span> = <span style="color:#86efac;font-weight:700">${firstProbVal}</span>`;
  captionEl.textContent = `${data.title}: Animasi titik kombinasi dan pertumbuhan batang probabilitas target.`;

  function draw() {
    ctx.clearRect(0, 0, W, H);

    // Garis sumbu bawah
    const chartLeft = 260;
    const chartRight = W - 40;
    const baseY = H - 40;
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(chartLeft, baseY);
    ctx.lineTo(chartRight, baseY);
    ctx.stroke();

    // 1. Gambar titik kombinasi di kiri
    const visibleRows = Math.min(rows.length, Math.floor((frame / 14) * rows.length) + 1);
    for (let r = 0; r < visibleRows; r++) {
      for (let c = 0; c < rows[r].length; c++) {
        const cx = 46 + c * 24;
        const cy = 58 + r * 30;
        ctx.beginPath();
        ctx.arc(cx, cy, 8, 0, Math.PI * 2);
        ctx.fillStyle = rows[r][c] === 1 ? "#f59e0b" : "#2dd4bf";
        ctx.fill();
      }
    }

    // 2. Gambar batang distribusi (tumpuk di target, lalu batang lain naik)
    const count = Math.min(labels.length, 15);
    const startIdx = Math.max(0, Math.min(labels.length - count, targetIdx - Math.floor(count / 2)));
    const sliceLabels = labels.slice(startIdx, startIdx + count);
    const sliceVals = vals.slice(startIdx, startIdx + count);
    const barW = Math.max(18, (chartRight - chartLeft) / count - 14);
    const gap = ((chartRight - chartLeft) - barW * count) / (count + 1);

    sliceVals.forEach((v, idx) => {
      const realIdx = startIdx + idx;
      const isTarget = realIdx === targetIdx;
      const fullH = (v / maxVal) * (baseY - 60);
      const x = chartLeft + gap + idx * (barW + gap);

      // Target naik dulu (frame 1-14), batang lain menyusul (frame 12-24)
      const progress = isTarget
        ? Math.min(1, frame / 14)
        : Math.max(0, Math.min(1, (frame - 11) / 11));
      const h = fullH * progress;

      if (h > 1) {
        ctx.fillStyle = isTarget ? "#a78bfa" : "#4c1d95";
        ctx.fillRect(x, baseY - h, barW, h);

        // Garis segmen tumpukan khusus target (seperti video)
        if (isTarget) {
          ctx.strokeStyle = "#111827";
          ctx.lineWidth = 2;
          for (let seg = 1; seg < 6; seg++) {
            const sy = baseY - (fullH / 6) * seg;
            if (sy > baseY - h) {
              ctx.beginPath();
              ctx.moveTo(x, sy);
              ctx.lineTo(x + barW, sy);
              ctx.stroke();
            }
          }
        }

        // Angka nilai di atas batang
        if (progress > 0.85) {
          ctx.fillStyle = "#e2e8f0";
          ctx.font = "12px Inter, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(Number(v).toFixed(count > 8 ? 2 : 4), x + barW / 2, baseY - h - 8);
        }
      }

      // Label sumbu X
      ctx.fillStyle = isTarget ? "#ffffff" : "#94a3b8";
      ctx.font = isTarget ? "bold 13px Inter, sans-serif" : "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(sliceLabels[idx], x + barW / 2, baseY + 22);
    });
  }

  draw();
  stageTimer = setInterval(() => {
    frame++;
    draw();
    if (frame >= totalFrames) clearInterval(stageTimer);
  }, 80);
}

/* ============ STEP-BY-STEP ANIMASI ============ */
function renderStepsAnimated(steps) {
  clearInterval(stepTimer);
  const box = document.getElementById("steps-container");
  box.innerHTML = steps.map((s, i) => `<div class="step-item" id="step-${i}"><strong>Langkah ${i + 1}:</strong> ${s}</div>`).join("");
  if (window.MathJax) MathJax.typesetPromise();

  let idx = 0;
  stepTimer = setInterval(() => {
    const el = document.getElementById(`step-${idx}`);
    if (el) el.classList.add("visible");
    idx++;
    if (idx >= steps.length) clearInterval(stepTimer);
  }, 600);
}

/* ============ 3 GRAFIK LENGKAP (CHART.JS) ============ */
function renderCharts(chartData) {
  if (primaryChart) primaryChart.destroy();
  if (cdfChart) cdfChart.destroy();

  const ctx1 = document.getElementById("primaryChart").getContext("2d");
  primaryChart = new Chart(ctx1, {
    type: chartData.type,
    data: {
      labels: chartData.labels,
      datasets: [{
        label: chartData.type === "bar" ? "PMF P(X=x)" : "PDF f(x)",
        data: chartData.primary,
        backgroundColor: "rgba(37, 99, 235, 0.55)",
        borderColor: "#2563eb",
        borderWidth: 2,
        fill: chartData.type === "line",
        tension: 0.3
      }]
    },
    options: { responsive: true, animation: { duration: 700 } }
  });

  const ctx2 = document.getElementById("cdfChart").getContext("2d");
  cdfChart = new Chart(ctx2, {
    type: "line",
    data: {
      labels: chartData.labels,
      datasets: [{
        label: "CDF P(X ≤ x)",
        data: chartData.cdf,
        borderColor: "#7c3aed",
        backgroundColor: "rgba(124, 58, 237, 0.14)",
        fill: true,
        tension: 0.25
      }]
    },
    options: { responsive: true, animation: { duration: 700 } }
  });
}

function animateSimulation(samples) {
  clearInterval(simTimer);
  if (simChart) simChart.destroy();

  const min = Math.min(...samples);
  const max = Math.max(...samples);
  const bins = 12;
  const width = (max - min) / bins || 1;
  const labels = Array.from({ length: bins }, (_, i) => (min + i * width).toFixed(2));
  const counts = new Array(bins).fill(0);

  const ctx = document.getElementById("simChart").getContext("2d");
  simChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label: "Frekuensi Simulasi",
        data: counts,
        backgroundColor: "rgba(5, 150, 105, 0.65)",
        borderColor: "#059669",
        borderWidth: 1
      }]
    },
    options: { responsive: true, animation: { duration: 150 } }
  });

  let i = 0;
  const badge = document.getElementById("sim-progress");
  simTimer = setInterval(() => {
    const batch = 50;
    for (let j = 0; j < batch && i < samples.length; j++, i++) {
      const b = Math.min(bins - 1, Math.floor((samples[i] - min) / width));
      counts[b]++;
    }
    simChart.update();
    badge.textContent = `${i} / ${samples.length} iterasi`;
    if (i >= samples.length) clearInterval(simTimer);
  }, 120);
}

/* ============ AI (GROQ) ============ */
async function runAIAnalysis() {
  if (!lastResult) return;
  const out = document.getElementById("ai-output");
  out.textContent = "Menganalisis hasil & menyusun soal studi kasus dengan AI...";
  const res = await fetch("/api/ai-analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: lastResult.title,
      probabilities: lastResult.probabilities,
      mean: lastResult.mean,
      std: lastResult.std,
      params: lastParams
    })
  });
  const data = await res.json();
  out.textContent = data.analysis || "Tidak ada respons.";
}

/* ============ EVENT LISTENER & MOBILE MENU ============ */
const sidebar = document.getElementById("sidebar");
document.getElementById("btn-menu-toggle").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

document.querySelectorAll(".nav-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentDist = btn.dataset.dist;
    sidebar.classList.remove("open");
    renderInputs(currentDist);
    runCalculation();
  });
});

document.getElementById("calc-form").addEventListener("submit", e => {
  e.preventDefault();
  runCalculation();
});
document.getElementById("btn-ai").addEventListener("click", runAIAnalysis);
document.getElementById("btn-replay-stage").addEventListener("click", () => lastResult && playStageAnimation(lastResult, lastParams));
document.getElementById("btn-play").addEventListener("click", () => lastResult && renderStepsAnimated(lastResult.steps));
document.getElementById("btn-reset").addEventListener("click", () => lastResult && animateSimulation(lastResult.simulation));

renderInputs(currentDist);
runCalculation();
