/* ═══════════════════════════════════════════
   heatmap.js — India Risk Heatmap
   Leaflet.js map + live GFS predictions
   ═══════════════════════════════════════════ */

let leafletMap = null;
let heatLayer = null;
let markerLayer = null;

const LEVEL_COLOR = {
    safe: '#00e676',
    watch: '#ffc107',
    danger: '#ff1744',
    unknown: '#6b7e9a',
};

const LEVEL_ICON = { safe: '🟢', watch: '🟡', danger: '🔴', unknown: '⚪' };

/* ──────────────────────────────────────────
   INIT MAP (once)
────────────────────────────────────────── */
function initMap() {
    if (leafletMap) return;

    leafletMap = L.map('indiaMap', {
        center: [22, 82],   // centre of India
        zoom: 4.5,
        zoomControl: true,
        attributionControl: false,
    });

    // Dark CartoDB tiles — matches the dashboard theme
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        maxZoom: 10,
        subdomains: 'abcd',
    }).addTo(leafletMap);

    // Attribution (small)
    L.control.attribution({ prefix: false })
        .addAttribution('© <a href="https://carto.com/">CARTO</a> · © OpenStreetMap')
        .addTo(leafletMap);

    markerLayer = L.layerGroup().addTo(leafletMap);
}

/* ──────────────────────────────────────────
   LOAD HEATMAP — calls /predict/regions
────────────────────────────────────────── */
async function loadHeatmap() {
    const btn = document.getElementById('btnHeatmap');
    btn.disabled = true;
    btn.textContent = '⏳ Analysing…';
    setLoading('heatmapLoader', true);
    setError('heatmapError', '');

    initMap();

    try {
        const r = await fetch(`${API}/predict/regions`);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const { regions } = await r.json();

        renderMapMarkers(regions);
        renderHeatLayer(regions);
        renderCityList(regions);
        renderHeatmapStats(regions);

        toast(`Heatmap updated — ${regions.length} cities analysed`, 'success');
    } catch (e) {
        setError('heatmapError', `⚠️ ${e.message === 'Failed to fetch' ? 'Cannot reach server — is it running?' : e.message}`);
        toast('Heatmap load failed', 'error');
    } finally {
        setLoading('heatmapLoader', false);
        btn.disabled = false;
        btn.textContent = '⚡ Run Analysis';
    }
}

/* ──────────────────────────────────────────
   MAP MARKERS — pulsing circles per city
────────────────────────────────────────── */
function renderMapMarkers(regions) {
    markerLayer.clearLayers();

    regions.forEach(r => {
        if (r.probability == null) return;

        const color = LEVEL_COLOR[r.level] || LEVEL_COLOR.unknown;
        const radius = 18 + r.probability * 30; // bigger = higher risk

        // Outer glow circle
        const glow = L.circleMarker([r.lat, r.lon], {
            radius: radius + 8,
            color: color,
            fillColor: color,
            fillOpacity: 0.12,
            weight: 0,
        });

        // Main circle
        const circle = L.circleMarker([r.lat, r.lon], {
            radius,
            color: color,
            fillColor: color,
            fillOpacity: 0.35,
            weight: 2,
        });

        // City name label
        const label = L.marker([r.lat, r.lon], {
            icon: L.divIcon({
                className: '',
                html: `<div class="map-city-label">
                 <span class="map-city-name">${r.city}</span>
                 <span class="map-city-pct" style="color:${color}">${(r.probability * 100).toFixed(1)}%</span>
               </div>`,
                iconAnchor: [0, -radius - 4],
            })
        });

        // Popup
        const popupHtml = `
      <div class="map-popup">
        <div class="mp-title">${LEVEL_ICON[r.level]} ${r.city}</div>
        <div class="mp-state">${r.state}</div>
        <div class="mp-row"><span>Risk</span><strong style="color:${color}">${(r.probability * 100).toFixed(2)}%</strong></div>
        <div class="mp-row"><span>Level</span><strong style="color:${color}">${r.level.toUpperCase()}</strong></div>
        <div class="mp-row"><span>Temp</span><strong>${r.temp_k ?? '—'} K</strong></div>
        <div class="mp-row"><span>Precip</span><strong>${r.precip_m != null ? r.precip_m.toFixed(5) : '—'} m</strong></div>
        <div class="mp-coords">${r.lat}°N, ${r.lon}°E</div>
      </div>`;

        glow.addTo(markerLayer);
        circle.addTo(markerLayer).bindPopup(popupHtml, { className: 'leaflet-dark-popup', maxWidth: 220 });
        label.addTo(markerLayer);
    });
}

/* ──────────────────────────────────────────
   HEAT LAYER — Leaflet.heat overlay
────────────────────────────────────────── */
function renderHeatLayer(regions) {
    if (heatLayer) { leafletMap.removeLayer(heatLayer); }

    const points = regions
        .filter(r => r.probability != null)
        .map(r => [r.lat, r.lon, r.probability]);   // [lat, lon, intensity]

    heatLayer = L.heatLayer(points, {
        radius: 45,
        blur: 30,
        maxZoom: 8,
        max: 1.0,
        gradient: { 0.0: '#00e676', 0.33: '#00e676', 0.4: '#ffc107', 0.66: '#ffc107', 0.75: '#ff1744', 1.0: '#ff1744' },
        minOpacity: 0.25,
    }).addTo(leafletMap);
}

/* ──────────────────────────────────────────
   CITY LIST SIDEBAR
────────────────────────────────────────── */
function renderCityList(regions) {
    const el = document.getElementById('cityList');
    el.innerHTML = regions.map((r, i) => {
        const color = LEVEL_COLOR[r.level] || LEVEL_COLOR.unknown;
        const pct = r.probability != null ? (r.probability * 100).toFixed(1) : '—';
        return `
      <div class="city-row" onclick="flyToCity(${r.lat}, ${r.lon}, '${r.city}')">
        <span class="city-rank">${i + 1}</span>
        <div class="city-info">
          <span class="city-nm">${r.city}</span>
          <span class="city-st">${r.state}</span>
        </div>
        <div class="city-bar-wrap">
          <div class="city-bar" style="width:${pct === '—' ? 0 : pct}%;background:${color}"></div>
        </div>
        <span class="city-pct" style="color:${color}">${pct}%</span>
        <span class="city-lvl-dot" style="background:${color}"></span>
      </div>`;
    }).join('');
}

function flyToCity(lat, lon, name) {
    if (!leafletMap) return;
    leafletMap.flyTo([lat, lon], 6.5, { duration: 1.2 });
}

/* ──────────────────────────────────────────
   STATS SUMMARY
────────────────────────────────────────── */
function renderHeatmapStats(regions) {
    const counts = { danger: 0, watch: 0, safe: 0 };
    regions.forEach(r => { if (counts[r.level] !== undefined) counts[r.level]++; });

    document.getElementById('hstatDanger').querySelector('.hstat-num').textContent = counts.danger;
    document.getElementById('hstatWatch').querySelector('.hstat-num').textContent = counts.watch;
    document.getElementById('hstatSafe').querySelector('.hstat-num').textContent = counts.safe;
    document.getElementById('heatmapStats').style.display = 'flex';
}

/* ──────────────────────────────────────────
   INIT on page load
────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
    // Init map shell immediately so it's visible
    initMap();
});
