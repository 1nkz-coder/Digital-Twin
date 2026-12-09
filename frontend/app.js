const API = (window.API_BASE || "").replace(/\/$/, "");
const STATUS = ["Normal", "Warning", "Fault"];
const COLORS = { ok: "#2f7d4f", warn: "#c58a12", fault: "#b23a2e", a: "#1f5f8b", b: "#8a5a9e", c: "#d07a2b", g: "#9aa39d" };
const CLASS = ["normal", "soiling", "partial shading", "bypass-diode short", "increased series resistance",
  "open circuit", "pump failure", "reduced coolant flow", "contact loss", "sensor fault"];
const charts = {};
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));

async function get(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(path + " " + r.status);
  return r.json();
}

function lineChart(id, datasets, yTitle, extra = {}) {
  if (charts[id]) { charts[id].data.datasets = datasets; charts[id].update("none"); return; }
  charts[id] = new Chart($(id), {
    type: "line",
    data: { datasets },
    options: {
      animation: false, parsing: false, normalized: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      elements: { point: { radius: 0 }, line: { borderWidth: 1.6 } },
      scales: {
        x: { type: "time", time: { tooltipFormat: "dd MMM HH:mm" }, grid: { display: false } },
        y: { title: { display: !!yTitle, text: yTitle }, ...(extra.y || {}) },
      },
      plugins: { legend: { labels: { boxWidth: 12 } }, ...(extra.plugins || {}) },
    },
  });
}

function series(rows, key) { return rows.map((r) => ({ x: Date.parse(r.ts), y: r[key] ?? null })); }

function draw(rows, thr) {
  const t = (r) => Date.parse(r.ts);
  lineChart("cPower", [
    { label: "PV power (W)", data: series(rows, "pv_P"), borderColor: COLORS.a },
    { label: "PVT power (W)", data: series(rows, "pvt_P"), borderColor: COLORS.c },
    { label: "Irradiance / 10 (W/m²)", data: rows.map((r) => ({ x: t(r), y: r.G == null ? null : r.G / 10 })), borderColor: COLORS.g, borderDash: [4, 3] },
  ], "W");
  lineChart("cTemp", [
    { label: "PVT outlet", data: series(rows, "T3"), borderColor: COLORS.fault },
    { label: "PVT inlet", data: series(rows, "T1"), borderColor: COLORS.a },
    { label: "PVT module", data: series(rows, "T2"), borderColor: COLORS.c },
    { label: "PV module", data: series(rows, "T4"), borderColor: COLORS.b },
    { label: "Ambient", data: series(rows, "Ta"), borderColor: COLORS.g },
  ], "°C");
  lineChart("cZ", [{ label: "max |z|", data: series(rows, "zB"), borderColor: COLORS.b, fill: false }], "σ");
  lineChart("cS", [{ label: "error", data: series(rows, "sC"), borderColor: COLORS.c }], "");
  const replay = rows.some((r) => r.truth_label !== null && r.truth_label !== undefined);
  $("truthNote").hidden = !replay;
  const ds = [{ label: "Twin status", data: rows.map((r) => ({ x: t(r), y: r.status ?? null })), borderColor: COLORS.fault,
    stepped: true, backgroundColor: "rgba(178,58,46,.12)", fill: true }];
  if (replay) ds.push({ label: "Injected fault (truth)", data: rows.map((r) => ({ x: t(r), y: r.truth_label > 0 ? -0.6 : -1 })),
    borderColor: COLORS.g, stepped: true });
  lineChart("cStatus", ds, "", { y: { min: replay ? -1.2 : -0.2, max: 2.2, ticks: { stepSize: 1, callback: (v) => STATUS[v] ?? "" } } });
}

function showLatest(r) {
  if (!r || !r.ts) { $("statusText").textContent = "No data yet"; return; }
  const s = r.status ?? 0;
  $("statusCard").className = "card status s" + s;
  $("statusText").textContent = r.status == null ? "Scoring…" : STATUS[s];
  $("statusTime").textContent = "Last record " + new Date(r.ts).toLocaleString();
  $("statusExpl").textContent = s > 0 ? r.explanation || "" : "All three models are within their normal ranges.";
  $("kG").textContent = fmt(r.G); $("kPV").textContent = fmt(r.pv_P, 1); $("kPVT").textContent = fmt(r.pvt_P, 1);
  $("kdT").textContent = r.T3 != null && r.T1 != null ? fmt(r.T3 - r.T1, 2) : "–";
  $("kZ").textContent = fmt(r.zB, 2); $("kS").textContent = fmt(r.sC, 3);
}

function showAlerts(list) {
  const tb = $("alerts").querySelector("tbody");
  tb.innerHTML = "";
  if (!list.length) { tb.innerHTML = '<tr><td colspan="6" class="muted">No alerts in this source yet.</td></tr>'; return; }
  for (const a of list.slice(0, 25)) {
    const tr = document.createElement("tr");
    const cells = [new Date(a.start_ts).toLocaleString(), a.end_ts ? new Date(a.end_ts).toLocaleString() : "",
      "", a.fault_class ? CLASS[a.fault_class] : "unclassified anomaly", a.explanation || "",
      a.open ? "open" : a.confirmed === true ? "confirmed" : a.confirmed === false ? "rejected" : "closed"];
    cells.forEach((c, i) => {
      const td = document.createElement("td");
      if (i === 2) { const p = document.createElement("span"); p.className = "pill p" + a.max_status; p.textContent = STATUS[a.max_status]; td.appendChild(p); }
      else td.textContent = c;
      tr.appendChild(td);
    });
    tb.appendChild(tr);
  }
}

async function refresh() {
  const dev = $("device").value, h = $("hours").value;
  try {
    const [rows, latest, alerts] = await Promise.all([
      get(`/api/series?device_id=${encodeURIComponent(dev)}&hours=${h}`),
      get(`/api/latest?device_id=${encodeURIComponent(dev)}`),
      get(`/api/alerts?device_id=${encodeURIComponent(dev)}`),
    ]);
    draw(rows); showLatest(latest); showAlerts(alerts);
  } catch (e) {
    $("statusText").textContent = "Waking the server…";
    $("statusExpl").textContent = "The free hosting tier sleeps when idle; the first request can take about a minute.";
  }
}

async function init() {
  try {
    const devs = await get("/api/devices");
    const sel = $("device");
    const ids = devs.length ? devs.map((d) => d.device_id) : ["replay-2019"];
    for (const id of ids) { const o = document.createElement("option"); o.value = id; o.textContent = id === "replay-2019" ? "Replay of 2019 test data" : id; sel.appendChild(o); }
    const hl = await get("/health"); $("health").textContent = ` · API online, ${hl.readings} readings stored.`;
  } catch (e) { const o = document.createElement("option"); o.value = "replay-2019"; o.textContent = "Replay of 2019 test data"; $("device").appendChild(o); }
  $("device").onchange = refresh; $("hours").onchange = refresh;
  refresh(); setInterval(refresh, 30000);
}
init();
