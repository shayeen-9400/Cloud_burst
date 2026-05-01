/* ═══════════════════════════════════════════
   CloudBurst AI — app.js
   All API calls, gauge animation, chart, table
   ═══════════════════════════════════════════ */

const API = 'http://localhost:8000';

/* ──────────────────────────────────────────
   ALERT SYSTEM — 3 Levels
   safe   : prob < 0.33   🟢
   watch  : prob 0.33–0.66 🟡
   danger : prob > 0.66   🔴
────────────────────────────────────────── */
let _lastAlertLevel = 'idle';

function getAlertLevel(prob) {
  if (prob < 0.33) return 'safe';
  if (prob < 0.66) return 'watch';
  return 'danger';
}

const ALERT_CONFIG = {
  safe: { icon: '🟢', label: 'SAFE', message: 'No cloudburst threat detected — conditions are stable' },
  watch: { icon: '🟡', label: 'WATCH', message: 'Elevated risk — monitor conditions closely' },
  danger: { icon: '🔴', label: 'DANGER', message: '⚠️ HIGH CLOUDBURST RISK — immediate attention required!' },
};

function updateAlertBanner(prob) {
  const level = getAlertLevel(prob);
  const cfg = ALERT_CONFIG[level];
  const banner = document.getElementById('alertBanner');

  // Update data-level (drives all CSS transitions)
  banner.setAttribute('data-level', level);

  document.getElementById('alertLevelText').textContent = cfg.label;
  document.getElementById('alertMessage').textContent = cfg.message;
  document.getElementById('alertProb').textContent = `${(prob * 100).toFixed(1)}%`;

  // Fire popup only when alert level changes
  if (level !== _lastAlertLevel) {
    showAlertPopup(level, prob, cfg);
    _lastAlertLevel = level;
  }
}

function showAlertPopup(level, prob, cfg) {
  // Remove any existing popup
  document.querySelectorAll('.alert-popup').forEach(el => el.remove());

  const popup = document.createElement('div');
  popup.className = `alert-popup ${level}`;
  popup.innerHTML = `
    <div class="popup-icon">${cfg.icon}</div>
    <div class="popup-body">
      <div class="popup-title">Alert Level: ${cfg.label}</div>
      <div class="popup-sub">
        Risk probability: <strong>${(prob * 100).toFixed(1)}%</strong><br/>
        ${cfg.message}
      </div>
    </div>`;
  document.body.appendChild(popup);

  // Auto-dismiss after 5 seconds (danger stays 8s)
  setTimeout(() => popup.remove(), level === 'danger' ? 8000 : 5000);
}


/* ──────────────────────────────────────────
   HELPERS
────────────────────────────────────────── */
function toast(msg, type = 'info') {
  const c = document.getElementById('toastContainer');
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => t.remove(), 3200);
}

function setLoading(id, active) {
  const el = document.getElementById(id);
  if (el) el.classList.toggle('active', active);
}

function setError(id, msg) {
  const el = document.getElementById(id);
  if (el) el.textContent = msg;
}

function fmtTime(date) {
  return date.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

/* ──────────────────────────────────────────
   CLOCK
────────────────────────────────────────── */
function updateClock() {
  const el = document.getElementById('navTime');
  if (el) el.textContent = new Date().toUTCString().replace('GMT', 'UTC');
}
updateClock();
setInterval(updateClock, 1000);

/* ──────────────────────────────────────────
   SERVER STATUS CHECK
────────────────────────────────────────── */
async function checkStatus() {
  const dot = document.getElementById('statusDot');
  const label = document.getElementById('statusLabel');
  try {
    const r = await fetch(`${API}/status`, { method: 'GET' });
    if (r.ok) {
      dot.className = 'status-dot online';
      label.textContent = 'Server Online';
    } else { throw new Error(); }
  } catch {
    dot.className = 'status-dot offline';
    label.textContent = 'Server Offline';
  }
}
checkStatus();
setInterval(checkStatus, 30000);

/* ──────────────────────────────────────────
   GAUGE ANIMATION
   Arc length = 267 (π × r ≈ π × 85)
────────────────────────────────────────── */
const ARC_LEN = 267;

function setGauge(prob) {
  const pct = Math.max(0, Math.min(1, prob));
  const offset = ARC_LEN - pct * ARC_LEN;
  const degrees = -90 + pct * 180;  // -90° → +90°

  const arc = document.getElementById('gaugeArc');
  const needle = document.getElementById('gaugeNeedle');
  const val = document.getElementById('gaugeValue');

  if (arc) arc.style.strokeDashoffset = offset;
  if (needle) needle.style.transform = `rotate(${degrees}deg)`;
  if (val) val.textContent = `${(pct * 100).toFixed(1)}%`;

  // Color the arc
  if (pct >= 0.5) {
    if (arc) arc.style.stroke = '#ff1744';
  } else if (pct >= 0.3) {
    if (arc) arc.style.stroke = '#ffab40';
  } else {
    if (arc) arc.style.stroke = 'url(#gaugeGrad)';
  }
}

function setResultBadge(risk) {
  const el = document.getElementById('resultBadge');
  if (!el) return;
  if (risk) {
    el.className = 'result-badge risk';
    el.innerHTML = '⚠️ HIGH RISK OF CLOUDBURST DETECTED';
  } else {
    el.className = 'result-badge no-risk';
    el.innerHTML = '✅ NO CLOUDBURST RISK';
  }
}

/* ──────────────────────────────────────────
   AI EXPLANATION
────────────────────────────────────────── */
let _lastExplainParams = null;

async function fetchExplanation(prob, tempK, precipM, city, state) {
  _lastExplainParams = { prob, tempK, precipM, city, state };

  const section     = document.getElementById('explainSection');
  const loader      = document.getElementById('explainLoader');
  const textEl      = document.getElementById('explainText');
  const sourceBadge = document.getElementById('explainSource');
  const footer      = document.getElementById('explainFooter');
  const chip        = document.getElementById('explainChip');

  section.style.display = 'block';
  loader.style.display  = 'flex';
  textEl.textContent    = '';
  footer.style.display  = 'none';

  try {
    const r = await fetch(`${API}/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        probability:   prob,
        temp_kelvin:   tempK   || 289.0,
        precip_meters: precipM || 0.0,
        city:  city  || null,
        state: state || null,
      })
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();

    const src = data.source || 'rule_based';
    const srcLabels = { gemini: '✨ Gemini AI', openai: '🤖 ChatGPT', rule_based: '📋 Rule-based' };
    sourceBadge.textContent = srcLabels[src] || src;
    sourceBadge.className   = `source-badge src-${src}`;

    loader.style.display = 'none';
    typewriterEffect(textEl, data.explanation || '—', 18);

    footer.style.display = 'block';
    const riskLabel = prob >= 0.66 ? '🔴 HIGH RISK' : prob >= 0.33 ? '🟡 WATCH' : '🟢 SAFE';
    chip.innerHTML = `<span>${riskLabel}</span><span>${(prob*100).toFixed(1)}% probability</span><span>${new Date().toLocaleTimeString()}</span>`;

  } catch (e) {
    loader.style.display = 'none';
    textEl.textContent = 'Could not load AI explanation. Check server connection.';
    console.warn('Explain failed:', e.message);
  }
}

function typewriterEffect(el, text, speed = 18) {
  el.textContent = '';
  let i = 0;
  const timer = setInterval(() => {
    el.textContent += text[i];
    i++;
    if (i >= text.length) clearInterval(timer);
  }, speed);
}

function refreshExplanation() {
  if (_lastExplainParams) {
    const { prob, tempK, precipM, city, state } = _lastExplainParams;
    fetchExplanation(prob, tempK, precipM, city, state);
  }
}

/* ──────────────────────────────────────────
   LIVE PREDICTION
────────────────────────────────────────── */
async function runLivePrediction() {
  const btn = document.getElementById('btnLive');
  btn.disabled = true;
  setLoading('liveLoader', true);
  setError('liveError', '');

  try {
    const r = await fetch(`${API}/predict`, { method: 'POST' });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${r.status}`);
    }
    const data = await r.json();

    const prob = data.cloudburst_probability;

    // Animate gauge
    setGauge(prob);
    setResultBadge(prob >= 0.5);
    updateAlertBanner(prob);

    // Fill meteo cards
    document.getElementById('liveTemp').textContent = data.temp_2m_kelvin != null ? data.temp_2m_kelvin.toFixed(2) : '—';
    document.getElementById('livePrecip').textContent = data.precip_meters != null ? data.precip_meters.toFixed(5) : '—';
    document.getElementById('liveTime').textContent = fmtTime(new Date());

    toast(`Live prediction: ${(prob * 100).toFixed(1)}% risk`, prob >= 0.5 ? 'error' : 'success');

    // Refresh history
    loadHistory();

    // Auto-trigger AI explanation
    fetchExplanation(prob, data.temp_2m_kelvin, data.precip_meters, null, null);
  } catch (e) {
    setError('liveError', `⚠️ ${e.message === 'Failed to fetch' ? 'Cannot reach server — is it running?' : e.message}`);
    toast('Live prediction failed', 'error');
  } finally {
    setLoading('liveLoader', false);
    btn.disabled = false;
  }
}

/* ──────────────────────────────────────────
   SYNC SLIDERS ↔ NUMBER INPUTS
────────────────────────────────────────── */
function syncSlider(type, val) {
  if (type === 'temp') {
    const v = Math.max(250, Math.min(330, +val));
    document.getElementById('tempSlider').value = v;
    document.getElementById('tempDisplay').textContent = v.toFixed(1) + ' K';
  } else {
    const v = Math.max(0, Math.min(0.01, +val));
    document.getElementById('precipSlider').value = v;
    document.getElementById('precipDisplay').textContent = v.toFixed(4) + ' m';
  }
}

// Also keep num inputs in sync with sliders
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('tempSlider').addEventListener('input', function () {
    document.getElementById('tempNum').value = (+this.value).toFixed(1);
  });
  document.getElementById('precipSlider').addEventListener('input', function () {
    document.getElementById('precipNum').value = (+this.value).toFixed(4);
  });
});

/* ──────────────────────────────────────────
   RING CHART ANIMATION (Manual Result)
────────────────────────────────────────── */
const RING_CIRC = 201; // 2π × 32

function setRing(prob) {
  const pct = Math.max(0, Math.min(1, prob));
  const offset = RING_CIRC - pct * RING_CIRC;
  const circle = document.getElementById('ringFill');
  const label = document.getElementById('manualProbLabel');

  if (circle) {
    circle.style.strokeDashoffset = offset;
    circle.style.stroke = pct >= 0.5
      ? '#ff1744'
      : pct >= 0.3
        ? '#ffab40'
        : '#00e676';
  }
  if (label) label.textContent = `${(pct * 100).toFixed(0)}%`;
}

/* ──────────────────────────────────────────
   MANUAL PREDICTION
────────────────────────────────────────── */
async function runManualPrediction() {
  const btn = document.getElementById('btnManual');
  btn.disabled = true;
  setLoading('manualLoader', true);
  setError('manualError', '');

  const temp = parseFloat(document.getElementById('tempSlider').value);
  const precip = parseFloat(document.getElementById('precipSlider').value);

  try {
    const r = await fetch(`${API}/predict/manual`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ temp_kelvin: temp, precip_meters: precip })
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${r.status}`);
    }
    const data = await r.json();
    const prob = data.cloudburst_probability;

    // Show manual result panel
    const panel = document.getElementById('manualResult');
    panel.style.display = 'block';

    setRing(prob);
    updateAlertBanner(prob);

    const verdict = document.getElementById('manualVerdict');
    verdict.className = `result-verdict ${prob >= 0.5 ? 'verdict-risk' : 'verdict-no-risk'}`;
    verdict.textContent = prob >= 0.5 ? '⚠️ HIGH RISK' : '✅ NO RISK';

    document.getElementById('manualMeta').innerHTML =
      `Temp: <strong>${temp.toFixed(1)} K</strong> &nbsp;·&nbsp; ` +
      `Precip: <strong>${precip.toFixed(4)} m</strong><br/>` +
      `Probability: <strong>${(prob * 100).toFixed(2)}%</strong>`;

    toast(`Manual: ${(prob * 100).toFixed(1)}% risk`, prob >= 0.5 ? 'error' : 'success');
    loadHistory();

    // Auto-trigger AI explanation
    fetchExplanation(prob, temp, precip, null, null);
  } catch (e) {
    setError('manualError', `⚠️ ${e.message === 'Failed to fetch' ? 'Cannot reach server — is it running?' : e.message}`);
    toast('Manual prediction failed', 'error');
  } finally {
    setLoading('manualLoader', false);
    btn.disabled = false;
  }
}

/* ──────────────────────────────────────────
   HISTORY LOAD — Chart + Table
────────────────────────────────────────── */
let historyChart = null;

async function loadHistory() {
  setLoading('chartLoader', true);
  try {
    const r = await fetch(`${API}/history`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const { records } = await r.json();

    renderChart(records);
    renderTable(records);

    document.getElementById('recordCount').textContent = `${records.length} record${records.length !== 1 ? 's' : ''}`;
  } catch (e) {
    console.warn('History load failed:', e.message);
    // Try to load from empty state gracefully
    renderTable([]);
    renderChart([]);
  } finally {
    setLoading('chartLoader', false);
  }
}

function renderChart(records) {
  const ctx = document.getElementById('historyChart').getContext('2d');

  // ── Limit to last 20 records for a clean view ──
  const slice = [...records].slice(-20);
  const labels = slice.map(r => r.timestamp ? r.timestamp.slice(11, 16) : ''); // show HH:MM only
  const probs = slice.map(r => r.risk_probability != null ? (r.risk_probability * 100) : 0);

  // Adaptive point size: hide dots when crowded, show only on hover
  const pointR = slice.length > 10 ? 0 : 4;
  const pointHoverR = 7;
  const ptColors = probs.map(p => p >= 50 ? '#ff1744' : '#00e676');

  if (historyChart) {
    historyChart.data.labels = labels;
    historyChart.data.datasets[0].data = probs;
    historyChart.data.datasets[0].pointRadius = probs.map(() => pointR);
    historyChart.data.datasets[0].pointBackgroundColor = ptColors;
    historyChart.data.datasets[0].pointBorderColor = ptColors;
    historyChart.update('active');
    return;
  }

  historyChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        label: 'Risk Probability (%)',
        data: probs,
        fill: true,
        borderColor: '#4fc3f7',
        backgroundColor: 'rgba(79,195,247,0.08)',
        pointBackgroundColor: probs.map(p => p >= 50 ? '#ff1744' : '#00e676'),
        pointBorderColor: probs.map(p => p >= 50 ? '#ff1744' : '#00e676'),
        pointRadius: 5,
        pointHoverRadius: 8,
        tension: 0.4,
        borderWidth: 2,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(4,13,26,0.95)',
          borderColor: 'rgba(79,195,247,0.3)',
          borderWidth: 1,
          titleColor: '#8ba3c0',
          bodyColor: '#e2eaf4',
          callbacks: {
            label: ctx => ` Risk: ${ctx.parsed.y.toFixed(2)}%`,
          }
        }
      },
      scales: {
        x: {
          ticks: { color: '#4a6080', maxRotation: 40, font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.04)' }
        },
        y: {
          min: 0, max: 100,
          ticks: { color: '#4a6080', callback: v => v + '%', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.06)' }
        }
      }
    }
  });

  // Draw 50% threshold line plugin
  const thresholdPlugin = {
    id: 'threshold',
    afterDraw(chart) {
      const { ctx, scales: { y } } = chart;
      const y50 = y.getPixelForValue(50);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = 'rgba(255,171,64,0.45)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(chart.chartArea.left, y50);
      ctx.lineTo(chart.chartArea.right, y50);
      ctx.stroke();
      ctx.fillStyle = 'rgba(255,171,64,0.7)';
      ctx.font = '10px Inter';
      ctx.fillText('Threshold 50%', chart.chartArea.right - 80, y50 - 5);
      ctx.restore();
    }
  };
  Chart.register(thresholdPlugin);
  historyChart.update();
}

function renderTable(records) {
  const tbody = document.getElementById('tableBody');
  if (!records || records.length === 0) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-row">No prediction history yet.</td></tr>';
    return;
  }

  // Show last 20 records newest first
  const rows = [...records].reverse().slice(0, 20);
  tbody.innerHTML = rows.map(r => {
    const isRisk = (r.prediction === 'RISK' || (r.risk_probability && r.risk_probability >= 0.5));
    return `
      <tr>
        <td>${r.timestamp || '—'}</td>
        <td>${r.temperature_K !== undefined ? Number(r.temperature_K).toFixed(2) : '—'}</td>
        <td>${r.precipitation_m !== undefined ? Number(r.precipitation_m).toFixed(5) : '—'}</td>
        <td><strong style="color:${isRisk ? '#ff6b8a' : '#00e676'}">${r.risk_probability !== undefined ? (r.risk_probability * 100).toFixed(2) + '%' : '—'}</strong></td>
        <td><span class="verdict-pill ${isRisk ? 'risk' : 'no-risk'}">${isRisk ? '⚠️ RISK' : '✅ NO RISK'}</span></td>
      </tr>`;
  }).join('');
}

/* ──────────────────────────────────────────
   CLEAR HISTORY
────────────────────────────────────────── */
async function clearHistory() {
  if (!confirm('Delete all prediction history records? This cannot be undone.')) return;

  const btn = document.getElementById('btnClear');
  btn.disabled = true;
  btn.textContent = '⏳ Clearing…';

  try {
    const r = await fetch(`${API}/history`, { method: 'DELETE' });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    renderTable([]);
    renderChart([]);
    document.getElementById('recordCount').textContent = '0 records';
    toast('History cleared ✓', 'success');
  } catch (e) {
    toast('Failed to clear history', 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = '🗑️ Clear';
  }
}

/* ──────────────────────────────────────────
   INIT
────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  loadHistory();
  // Auto-refresh live prediction every 60s
  setInterval(() => {
    toast('Auto-refreshing live prediction…', 'info');
    runLivePrediction();
  }, 60 * 1000);
});
