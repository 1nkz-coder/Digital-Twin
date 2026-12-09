// PVT Digital Twin dashboard. Live values come from the API; offline evaluation numbers come
// from results.json, which scripts/export_dashboard_results.py builds from the saved artifacts.
const API = (window.API_BASE || "").replace(/\/$/, "");
const STATUS = ["Normal", "Warning", "Fault"];
const ICON = ["🟢 Normal", "🟠 Warning", "🔴 Fault"];
const CLASS = ["normal", "soiling", "partial shading", "bypass-diode short", "increased series resistance",
  "open circuit", "pump failure", "reduced coolant flow", "contact loss", "sensor fault"];
const COL = { accent: "#58a6ff", green: "#3fb950", yellow: "#d29922", orange: "#f0883e", red: "#f85149", purple: "#bc8cff", grey: "#8b949e" };
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 0) => (v === null || v === undefined || Number.isNaN(+v) ? "–" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v == null ? "–" : (100 * v).toFixed(d) + "%");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const dateFmt = (s) => new Date(s).toLocaleString([], { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
let R = null; // offline results
const charts = {};

// ── tabs ──
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
  document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
  t.classList.add("active"); $("page-" + t.dataset.page).classList.add("active");
  Object.values(charts).forEach((c) => c.resize());
}));

// ── chart helpers (dark theme as in the original design) ──
Chart.defaults.color = COL.grey; Chart.defaults.font.size = 11;
const grid = { color: "rgba(255,255,255,.05)" };
const tip = { backgroundColor: "#161b22", titleColor: "#e6edf3", bodyColor: "#8b949e", borderColor: "#30363d", borderWidth: 1 };
function chart(id, type, data, opt = {}) {
  if (charts[id]) { charts[id].data = data; charts[id].options = mergeOpt(type, opt); charts[id].update("none"); return; }
  charts[id] = new Chart($(id), { type, data, options: mergeOpt(type, opt) });
}
function mergeOpt(type, opt) {
  const base = { responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { labels: { boxWidth: 12, color: COL.grey } }, tooltip: tip } };
  if (type !== "doughnut") base.scales = { x: { grid, ticks: { color: COL.grey } }, y: { grid, ticks: { color: COL.grey } } };
  return deepMerge(base, opt);
}
function deepMerge(a, b) {
  for (const k in b) a[k] = b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) && a[k] ? deepMerge(a[k], b[k]) : b[k];
  return a;
}
const timeX = { type: "time", time: { tooltipFormat: "dd MMM HH:mm" }, grid: { display: false } };
const line = (label, data, color, extra = {}) => ({ label, data, borderColor: color, backgroundColor: "transparent", pointRadius: 0, borderWidth: 1.5, spanGaps: false, ...extra });
const pts = (rows, f) => rows.map((r) => ({ x: Date.parse(r.ts), y: f(r) }));

async function get(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(path + " " + r.status);
  return r.json();
}

// ═════════════ OVERVIEW ═════════════
function overview(S, latest, alertsList) {
  const live = $("liveBadge");
  live.classList.toggle("off", !S.n_records);
  $("liveText").textContent = S.n_records ? `System Active — ${S.n_records.toLocaleString()} Records Processed` : "No data yet";
  // banner
  const st = latest && latest.status != null ? latest.status : null;
  const banner = $("mainAlert");
  banner.className = "alert-banner " + (st === 2 ? "alert-fault" : st === 1 ? "alert-anomaly" : "alert-normal");
  banner.querySelector(".ic").textContent = st === 2 ? "🚨" : st === 1 ? "⚠️" : "🟢";
  const when = latest && latest.ts ? ` (${dateFmt(latest.ts)})` : "";
  $("mainAlertText").innerHTML = st == null ? "Waiting for the first scored record…"
    : `<strong>Digital Twin status: ${STATUS[st]}${when}.</strong>&nbsp;` +
      esc(st > 0 ? latest.explanation : "All three models are within their normal ranges.") +
      (S.alerts ? ` ${S.alerts.total} alert${S.alerts.total === 1 ? "" : "s"} raised since ${new Date(S.first_ts).toLocaleDateString()}.` : "");

  $("kRecords").textContent = (S.n_records || 0).toLocaleString();
  $("kRecordsSub").textContent = S.n_records ? `15-min intervals · ${S.n_daytime.toLocaleString()} daytime` : "15-min intervals";
  $("kSource").textContent = $("device").value === "replay-2019" ? "Replay of 2019 test data" : "Live rig";
  $("kAlerts").textContent = S.alerts ? S.alerts.total : "–";
  $("kAlertsSub").textContent = S.alerts ? `${S.alerts.fault} fault · ${S.alerts.warning} warning` : "";
  $("kGain").textContent = S.means && S.means.dT != null ? fmt(S.means.dT, 2) + "°C" : "–";
  $("kGainSub").textContent = "Live";

  const D = S.daily || [];
  const dd = D.map((d) => d.date);
  chart("cDaily", "bar", { labels: dd, datasets: [
    { label: "Insolation (kWh/m²)", data: D.map((d) => d.H), backgroundColor: "rgba(88,166,255,.55)", yAxisID: "y" },
    { type: "line", label: "PV energy (Wh)", data: D.map((d) => d.E_pv), borderColor: COL.orange, pointRadius: 2, yAxisID: "y2" },
    { type: "line", label: "PVT electrical energy (Wh)", data: D.map((d) => d.E_pvt), borderColor: COL.purple, pointRadius: 2, yAxisID: "y2" },
  ] }, { scales: { y: { title: { display: true, text: "kWh/m²" } }, y2: { position: "right", grid: { display: false }, title: { display: true, text: "Wh" } } } });

  chart("cDailyStatus", "bar", { labels: dd, datasets: [
    { label: "Normal", data: D.map((d) => d.n_day ? 100 * (d.n_day - d.n_warn - d.n_fault) / d.n_day : null), backgroundColor: "rgba(63,185,80,.6)" },
    { label: "Warning", data: D.map((d) => d.n_day ? 100 * d.n_warn / d.n_day : null), backgroundColor: "rgba(240,136,62,.7)" },
    { label: "Fault", data: D.map((d) => d.n_day ? 100 * d.n_fault / d.n_day : null), backgroundColor: "rgba(248,81,73,.75)" },
  ] }, { scales: { x: { stacked: true }, y: { stacked: true, max: 100, title: { display: true, text: "% of daytime records" } } } });

  const sc = S.status_counts || {};
  const n0 = sc["0"] || 0, n1 = sc["1"] || 0, n2 = sc["2"] || 0, nd = n0 + n1 + n2;
  chart("cStatusPie", "doughnut", { labels: ["Normal", "Warning", "Fault"], datasets: [{ data: [n0, n1, n2],
    backgroundColor: ["rgba(63,185,80,.7)", "rgba(240,136,62,.75)", "rgba(248,81,73,.75)"], borderWidth: 0 }] });

  const lastPI = (m) => { for (let i = D.length - 1; i >= 0; i--) if (D[i]["PI_" + m] != null) return D[i]["PI_" + m]; return null; };
  const bars = [
    ["PV performance index (latest day)", lastPI("pv"), COL.accent],
    ["PVT performance index (latest day)", lastPI("pvt"), COL.purple],
    ["Data completeness", S.completeness, COL.green],
    ["Normal operation (daytime)", nd ? n0 / nd : null, COL.green],
    ["Records in warning or fault", nd ? (n1 + n2) / nd : null, COL.orange],
  ];
  $("healthBars").innerHTML = bars.map(([l, v, c]) => `<div class="pbar-wrap"><div class="pbar-label"><span>${l}</span><span style="color:${c}">${v == null ? "–" : pct(v)}</span></div>
    <div class="pbar"><div class="pbar-fill" style="width:${v == null ? 0 : Math.min(100, 100 * v)}%;background:${c}"></div></div></div>`).join("");

  const m = S.means || {};
  const rows = [["T1 PVT inlet", m.T1, "°C", 1], ["T2 PVT module", m.T2, "°C", 1], ["T3 PVT outlet", m.T3, "°C", 1], ["T4 PV module", m.T4, "°C", 1],
    ["T5 tank", m.T5, "°C", 1], ["Ambient", m.Ta, "°C", 1], ["Peak irradiance", S.peak_G, " W/m²", 0], ["Avg wind speed", m.ws, " m/s", 2]];
  $("sensorRows").innerHTML = rows.map(([l, v, u, d]) => `<div class="metric-row"><span>${l}</span><span class="metric-val">${v == null ? "–" : fmt(v, d) + u}</span></div>`).join("");
}

// ═════════════ REAL-TIME ═════════════
function realtime(rows, latest) {
  const thr = R ? R.twin.thresholds : null;
  const expT3 = (r) => (r.exp_dT != null && r.T1 != null ? r.T1 + r.exp_dT : null);
  const day = rows.filter((r) => r.G != null && r.G >= 50);
  // KPIs from the latest daytime record that has a Model B prediction
  const lastB = [...rows].reverse().find((r) => r.exp_dT != null);
  if (lastB) {
    $("lT3").textContent = fmt(lastB.T3, 2) + "°C";
    $("lT3e").textContent = fmt(expT3(lastB), 2) + "°C";
    const res = lastB.T3 - expT3(lastB);
    $("lRes").textContent = (res >= 0 ? "+" : "") + fmt(res, 2) + "°C";
    $("lRes").style.color = Math.abs(lastB.z_dT) >= 3 ? COL.red : Math.abs(lastB.z_dT) >= 2 ? COL.yellow : COL.accent;
    $("lResZ").textContent = `${fmt(lastB.z_dT, 1)} σ on the outlet–inlet rise · ${dateFmt(lastB.ts)}`;
  } else { ["lT3", "lT3e", "lRes"].forEach((i) => ($(i).textContent = "–")); $("lResZ").textContent = "no daytime record in this window"; }
  if (latest && latest.p_fault != null) {
    $("lProb").textContent = pct(latest.p_fault);
    $("lProb").style.color = latest.p_fault >= 0.5 ? COL.red : latest.p_fault >= 0.35 ? COL.orange : COL.green;
  }
  $("lastTs").textContent = latest && latest.ts ? "Last record: " + dateFmt(latest.ts) : "";

  chart("cT3", "line", { datasets: [line("Observed T3 (°C)", pts(rows, (r) => r.T3), COL.accent),
    line("Expected T3, Model B (°C)", pts(rows, expT3), COL.green, { borderDash: [5, 3] }),
    line("T1 inlet (°C)", pts(rows, (r) => r.T1), COL.grey, { borderWidth: 1 })] }, { scales: { x: timeX } });
  chart("cPow", "line", { datasets: [line("PV observed (W)", pts(rows, (r) => r.pv_P), COL.orange),
    line("PV expected (W)", pts(rows, (r) => r.exp_pv_P), COL.orange, { borderDash: [5, 3], borderWidth: 1.2 }),
    line("PVT observed (W)", pts(rows, (r) => r.pvt_P), COL.purple),
    line("PVT expected (W)", pts(rows, (r) => r.exp_pvt_P), COL.purple, { borderDash: [5, 3], borderWidth: 1.2 })] }, { scales: { x: timeX } });
  const flat = (v) => rows.length ? [{ x: Date.parse(rows[0].ts), y: v }, { x: Date.parse(rows[rows.length - 1].ts), y: v }] : [];
  chart("cZ", "line", { datasets: [line("max |z| (σ)", pts(rows, (r) => r.zB), COL.accent, { fill: true, backgroundColor: "rgba(88,166,255,.08)" }),
    ...(thr ? [line(`Alert threshold ${thr.z_fault} σ`, flat(thr.z_fault), COL.red, { borderDash: [6, 3] })] : [])] }, { scales: { x: timeX } });
  chart("cS", "line", { datasets: [line("Reconstruction error", pts(rows, (r) => r.sC), COL.orange, { fill: true, backgroundColor: "rgba(240,136,62,.08)" }),
    ...(thr ? [line("Warning (95th pct.)", flat(thr.tauC_low), COL.yellow, { borderDash: [6, 3] }), line("Fault (99th pct.)", flat(thr.tauC_high), COL.red, { borderDash: [6, 3] })] : [])] }, { scales: { x: timeX } });

  const replay = rows.some((r) => r.truth_label != null);
  $("truthNote").hidden = !replay;
  const sd = [line("Twin status", pts(rows, (r) => r.status ?? null), COL.red, { stepped: true, fill: true, backgroundColor: "rgba(248,81,73,.12)" })];
  if (replay) sd.push(line("Injected fault (truth)", pts(rows, (r) => (r.truth_label > 0 ? -0.5 : -1)), COL.grey, { stepped: true }));
  chart("cStatus", "line", { datasets: sd }, { scales: { x: timeX, y: { min: replay ? -1.2 : -0.2, max: 2.2, afterBuildTicks: (ax) => { ax.ticks = [0, 1, 2].map((v) => ({ value: v })); }, ticks: { autoSkip: false, callback: (v) => STATUS[v] ?? "" } } } });

  $("logBody").innerHTML = day.slice(-60).reverse().map((r) => {
    const s = r.status ?? 0;
    return `<tr><td>${dateFmt(r.ts)}</td><td>${fmt(r.G)}</td><td>${fmt(r.T4, 2)}</td><td>${fmt(r.T3 - r.T1, 2)}</td><td>${fmt(expT3(r), 2)}</td><td>${fmt(r.T3, 2)}</td>
      <td>${fmt(r.zB, 2)}</td><td>${fmt(r.sC, 3)}</td><td>${r.p_fault == null ? "–" : fmt(100 * r.p_fault, 1)}</td><td class="st-${s}">${ICON[s]}</td></tr>`;
  }).join("") || `<tr><td colspan="10" class="muted">No daytime records in this window yet.</td></tr>`;
}

// ═════════════ FAULTS ═════════════
function faults(S, alertsList) {
  const A = S.alerts || { total: 0, fault: 0, warning: 0, by_class: {}, unclassified: 0 };
  $("fFault").textContent = A.fault; $("fWarn").textContent = A.warning;
  $("fFaultSub").textContent = A.total ? `${Math.round(100 * A.fault / A.total)}% of alerts` : "Live";
  const bc = Object.entries(A.by_class).sort((a, b) => b[1] - a[1]);
  $("fTop").textContent = bc.length ? CLASS[+bc[0][0]] : "none yet";
  $("fTopSub").textContent = bc.length ? `${bc[0][1]} alert${bc[0][1] > 1 ? "s" : ""}` : "";
  const labels = CLASS.slice(1).concat(["not recognised"]);
  chart("cAlertClass", "bar", { labels, datasets: [{ label: "Alerts", data: CLASS.slice(1).map((_, i) => A.by_class[String(i + 1)] || 0).concat([A.unclassified]),
    backgroundColor: "rgba(248,81,73,.65)" }] }, { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { ticks: { precision: 0 } } } });

  if (R) {
    const ss = R.twin.single, ks = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];
    const ds = [["Digital twin", ss.twin, COL.green], ["Model A alone", ss.A, COL.red], ["Model B alone", ss.B, COL.accent], ["Model C alone", ss.C, COL.orange]];
    chart("cRecallClass", "bar", { labels: ks.map((k) => CLASS[+k]), datasets: ds.map(([l, o, c]) => ({ label: l, data: ks.map((k) => 100 * o.recall_by_class[k]), backgroundColor: c + "b0" })) },
      { indexAxis: "y", scales: { x: { max: 100, title: { display: true, text: "% of episodes detected" } } } });
    const t = R.twin.thresholds;
    $("ruleFault").innerHTML = `Model A gives a fault class with probability ≥ ${t.pA_fault}, <strong>and</strong> Model B (|z| ≥ ${t.z_fault} σ) or Model C (error above its 99th percentile) agrees, for at least ${t.k_fault} consecutive records (${t.k_fault * 15} min).<br>Or: Models B and C both exceed their fault limits for ${t.k_unclass} records while Model A sees no known pattern (unrecognised fault).<br><strong style="color:var(--text)">Action:</strong> inspect the rig; the alert names the likely fault and its evidence.`;
    $("ruleWarn").innerHTML = `Any one signal is raised for at least ${t.k_warn} consecutive records (1 h): Model A probability ≥ ${t.pA_warn}, Model B |z| ≥ ${t.z_warn} σ, or Model C error above its 95th percentile.<br><strong style="color:var(--text)">Action:</strong> watch the next readings; most warnings clear on their own.`;
    const dg = R.degradation;
    $("ruleDeg").innerHTML = `Daily measured ÷ expected energy drifts down. The CUSUM alarms when the shortfall builds past h = ${fmt(dg.h, 3)} (5 standard deviations of the healthy daily index).<br><strong style="color:var(--text)">Action:</strong> schedule cleaning or an I–V check.`;
    $("logic").innerHTML = [
      `<span class="kw">FOR EACH</span> 15-min record:`,
      `  → physics layer: <span class="v">P_exp</span> (single-diode), <span class="v">Q_exp</span> (heat gain)`,
      `  → Model A: <span class="v">p_class</span> = XGBoost(76 features), TreeSHAP evidence`,
      `  → Model B: <span class="v">z</span> = (observed − LSTM expected) / σ(irradiance bin), for T2, T3−T1, T4, PV and PVT power`,
      `  → Model C: <span class="v">s</span> = autoencoder reconstruction error over the last 2 h`,
      `  <span class="kw">IF</span>  p_class ≥ ${t.pA_fault} AND (|z| ≥ ${t.z_fault} OR s ≥ τ99) for ${t.k_fault} records  → <span style="color:var(--red)">🔴 FAULT (class named)</span>`,
      `  <span class="kw">ELIF</span> |z| ≥ ${t.z_fault} AND s ≥ τ99 AND p_class < ${t.pA_warn} for ${t.k_unclass} records → <span style="color:var(--red)">🔴 FAULT (not recognised)</span>`,
      `  <span class="kw">ELIF</span> any single signal raised for ${t.k_warn} records          → <span style="color:var(--orange)">🟠 WARNING</span>`,
      `  <span class="kw">ELSE</span>                                                → <span style="color:var(--green)">🟢 NORMAL</span>`,
      `<span class="kw">EACH DAY</span>: PI = Σ P / Σ P_exp → CUSUM → <span style="color:var(--yellow)">🟡 DEGRADATION</span> when above h`,
    ].join("\n");
  }

  $("alertBody").innerHTML = alertsList.slice(0, 40).map((a) => {
    const state = a.open ? "open" : a.confirmed === true ? "confirmed" : a.confirmed === false ? "rejected" : "closed";
    return `<tr><td>${dateFmt(a.start_ts)}</td><td>${a.end_ts ? dateFmt(a.end_ts) : ""}</td><td class="st-${a.max_status}">${ICON[a.max_status]}</td>
      <td>${a.fault_class ? CLASS[a.fault_class] : "not recognised"}</td><td class="wrap">${esc(a.explanation)}</td><td>${state}</td></tr>`;
  }).join("") || `<tr><td colspan="6" class="muted">No alerts yet.</td></tr>`;
}

// ═════════════ DEGRADATION ═════════════
function degradation(S) {
  const D = S.daily || [], dg = S.degradation_ref || (R && R.degradation) || {};
  const dd = D.map((d) => d.date);
  const lastValid = (m) => { for (let i = D.length - 1; i >= 0; i--) if (D[i]["PI_" + m] != null) return D[i]; return null; };
  for (const [m, id] of [["pv", "dPv"], ["pvt", "dPvt"]]) {
    const d = lastValid(m);
    $(id).textContent = d ? fmt(100 * d["PI_" + m], 1) : "–";
    $(id + "Sub").textContent = d ? `% of expected energy · ${d.date}` : "no valid day yet";
  }
  const last = D[D.length - 1];
  if (last && dg.h) {
    const worst = Math.max(last.cusum_pv, last.cusum_pvt), alarm = worst > dg.h;
    $("dCusum").textContent = alarm ? "ALARM" : "Within limits";
    $("dCusum").style.color = alarm ? COL.red : worst > dg.h / 2 ? COL.yellow : COL.green;
    $("dCusumSub").textContent = `largest CUSUM ${fmt(worst, 4)} vs h = ${fmt(dg.h, 4)}`;
  }
  if (R) {
    const g = R.degradation;
    $("dSens").textContent = "1 %";
    $("dSensSub").textContent = `loss found in ${g.pv_1pct.median_delay_days} days (PV) and ${g.pvt_1pct.median_delay_days} days (PVT), median, offline test`;
  }
  const excl = D.map((d) => (d.acute_fault ? 1 : null));
  chart("cPI", "line", { labels: dd, datasets: [
    { label: "PV", data: D.map((d) => (d.PI_pv == null ? null : 100 * d.PI_pv)), borderColor: COL.accent, pointRadius: 3, spanGaps: false },
    { label: "PVT", data: D.map((d) => (d.PI_pvt == null ? null : 100 * d.PI_pvt)), borderColor: COL.purple, pointRadius: 3, spanGaps: false },
    { label: "Healthy mean", data: dd.map(() => (dg.mu ? 100 * dg.mu : null)), borderColor: COL.green, borderDash: [6, 3], pointRadius: 0 },
    { label: "Day left out (acute fault)", data: excl.map((e) => (e ? 100 * (dg.mu || 1) : null)), borderColor: COL.red, pointBorderColor: COL.red, pointBorderWidth: 2, pointRadius: 6, pointStyle: "crossRot", showLine: false },
  ] }, { scales: { y: { title: { display: true, text: "% of expected energy" } } } });
  chart("cCusum", "line", { labels: dd, datasets: [
    { label: "CUSUM PV", data: D.map((d) => d.cusum_pv), borderColor: COL.accent, pointRadius: 2, stepped: true },
    { label: "CUSUM PVT", data: D.map((d) => d.cusum_pvt), borderColor: COL.purple, pointRadius: 2, stepped: true },
    { label: "Alarm limit h", data: dd.map(() => dg.h), borderColor: COL.red, borderDash: [6, 3], pointRadius: 0 },
  ] }, { scales: { y: { min: 0 } } });
  chart("cGain", "bar", { labels: dd, datasets: [{ label: "Mean T3 − T1 (°C)", data: D.map((d) => d.dT), backgroundColor: "rgba(188,140,255,.6)" }] });

  const sd = dg.k ? dg.k * 2 : null;
  $("degGuide").innerHTML = sd ? [
    [`Index within ±${fmt(100 * sd, 1)} % of the healthy mean`, "✓ Healthy", COL.green],
    ["CUSUM above zero but below h / 2", "⚠ Monitor", COL.yellow],
    ["CUSUM between h / 2 and h", "🔶 Investigate", COL.orange],
    ["CUSUM above h", "🔴 Degradation alarm", COL.red],
  ].map(([a, b, c]) => `<div class="metric-row"><span>${a}</span><span class="metric-val" style="color:${c}">${b}</span></div>`).join("") : "";
  $("degFormula").innerHTML = dg.mu ? `<strong>How it is computed</strong><br>PI(day) = Σ measured power ÷ Σ single-diode expected power, records with G ≥ ${dg.G_min || 300} W/m²<br>
    CUSUM(day) = max(0, CUSUM(day−1) + (μ − PI) − k), with μ = ${fmt(dg.mu, 4)}, k = ${fmt(dg.k, 4)}, h = ${fmt(dg.h, 4)}<br>
    μ is the mean healthy index on the validation months; k and h are 0.5 and 5 standard deviations of it.` : "";
}

// ═════════════ MODELS (offline results) ═════════════
function models() {
  if (!R) return;
  const row = (l, v, c) => `<div class="metric-row"><span>${l}</span><span class="metric-val"${c ? ` style="color:${c}"` : ""}>${v}</span></div>`;
  const a = R.model_a, b = R.model_b, c = R.model_c, pm = (o, d = 3) => `${fmt(o.mean, d)} ± ${fmt(o.sd, d)}`;
  $("mA").innerHTML = row("Algorithm", "XGBoost, class weights") + row("Features", a.n_features) + row("Fault classes", "9 + normal")
    + row("Macro-F1 (5 seeds)", pm(a.macro_f1), COL.green) + row("MCC", pm(a.mcc), COL.green)
    + row("Weakest class recall", `contact loss ${pct(a.recall.F8_contact_loss, 0)}`, COL.orange)
    + row("Explanations", `TreeSHAP · ${pct(a.shap_consistent, 0)} physically consistent`);
  $("mB").innerHTML = row("Algorithm", `LSTM, ${b.params.layers} × ${b.params.units} units`) + row("Window", `${b.params.window} records (4 h)`)
    + row("R² PVT module temp", fmt(b.r2.T2.mean, 3), COL.green) + row("R² outlet − inlet rise", fmt(b.r2.dT.mean, 3), COL.green)
    + row("R² PV power", fmt(b.r2.pv_P.mean, 3), COL.green) + row("RMSE outlet − inlet rise", fmt(b.rmse.dT.mean, 2) + " °C")
    + row("Explanations", `expected gradients · ${pct(b.shap_consistent, 0)} consistent`);
  $("mC").innerHTML = row("Algorithm", "LSTM autoencoder") + row("Window / latent", `${c.params.window} records / ${c.params.latent}`)
    + row("Training", "healthy data only") + row("Thresholds", "95th / 99th pct. of validation error")
    + row("ROC-AUC (records)", fmt(c.auc, 3), COL.green) + row("vs Model B residual", `${fmt(R.model_b_auc, 3)} (DeLong p = ${fmt(R.delong_p, 3)})`)
    + row("Explanations", `expected gradients · ${pct(c.shap_consistent, 0)} consistent`);

  const cv = R.twin.curves, sty = { twin: ["Digital twin", COL.green], A: ["Model A", COL.red], B: ["Model B", COL.accent], C: ["Model C", COL.orange] };
  chart("cCurve", "scatter", { datasets: Object.entries(sty).map(([k, [l, col]]) => ({ label: l, data: cv[k].map(([x, y]) => ({ x, y: 100 * y })),
    borderColor: col, backgroundColor: col, showLine: true, stepped: "after", pointRadius: 1.5, borderWidth: 1.5 })) },
    { scales: { x: { min: 0, max: 1.5, title: { display: true, text: "False alarms per day (fault-free stream)" } }, y: { min: 50, max: 101, title: { display: true, text: "% of fault episodes detected" } } } });

  const T = ["T2", "dT", "T4", "pv_P", "pvt_P"], TL = ["PVT module T", "Outlet − inlet", "PV module T", "PV power", "PVT power"];
  chart("cR2", "bar", { labels: TL, datasets: [{ label: "Model B", data: T.map((t) => b.r2[t].mean), backgroundColor: "rgba(63,185,80,.65)" },
    { label: "Repeat previous reading", data: T.map((t) => b.persistence_r2[t]), backgroundColor: "rgba(139,148,158,.45)" }] }, { scales: { y: { min: 0, max: 1 } } });

  const s = R.twin.single, m = R.twin.matched;
  const tr = (l, o, p) => `<tr><td>${l}</td><td>${pct(o.recall, 1)}</td><td>${fmt(o.false_alarms_per_day ?? o.false_alarms_per_day_test_clean, 2)}</td><td>${fmt(o.median_delay_h, 2)} h</td><td>${p}</td></tr>`;
  $("cmpTable").innerHTML = `<thead><tr><th>Detector</th><th>Episodes found</th><th>False alarms/day</th><th>Median delay</th><th>Twin better? (McNemar, Holm)</th></tr></thead><tbody>
    ${tr("Digital twin", s.twin, "–")}${tr("Model A alone", s.A, `p = ${fmt(m.A.p_holm, 2)}`)}${tr("Model B alone", s.B, `p = ${fmt(m.B.p_holm, 2)}`)}${tr("Model C alone", s.C, `p = ${fmt(m.C.p_holm, 4)}`)}</tbody>`;
  $("cmpNote").textContent = `Rows show each detector at its own setting. The McNemar test compares the twin with each model after setting that model to the same false-alarm rate as the twin on fault-free validation data. The twin finds significantly more episodes than Model C; against Models A and B the difference is not significant, although the twin's curve lies above theirs.`;

  $("sRecall").textContent = pct(s.twin.recall, 1);
  $("sRecallL").innerHTML = `of ${R.test_episodes} injected fault episodes detected<br>(median delay ${fmt(s.twin.median_delay_h * 60, 0)} min)`;
  $("sFA").textContent = fmt(s.twin.false_alarms_per_day, 2);
  $("sFAL").innerHTML = `false alarms per day on fault-free data<br>(${pct(s.twin_fault_only.precision, 0)} of Fault-level alerts are real)`;
  $("sSeed").textContent = pct(R.twin.seeds.status_agreement, 1);
  $("sSeedL").innerHTML = `status agreement across 5 training seeds<br>(recall ${pct(R.twin.seeds.recall.mean, 1)} ± ${fmt(100 * R.twin.seeds.recall.sd, 1)} pts)`;
}

// ═════════════ BUILD STEPS ═════════════
const STEPS = [
  ["PHASE 1 — Data and Physics", [
    ["Assemble the Griffin record", "Monthly sheets of the Griffin PV/PVT rig are reshaped into one 15-minute time series: irradiance, ambient temperature, wind, humidity, five temperatures (<code>T1</code> PVT inlet, <code>T2</code> PVT module, <code>T3</code> PVT outlet, <code>T4</code> PV module, <code>T5</code> tank). Logger error codes become missing values; January–February are hourly and used only for exploration."],
    ["Add electrical and thermal outputs from physics", "PV and PVT current, voltage and power are computed with the De Soto single-diode model (pvlib), cell temperature from the back-sheet sensor, and heat gain from Q = ṁ c<sub>p</sub> (T3 − T1). These give the twin its physics reference: for any sun and temperature it knows the expected power and heat."],
    ["Split by month blocks", "March–December data are split chronologically by month blocks (204 / 41 / 47 days for training / validation / test) so no model sees the future."],
  ]],
  ["PHASE 2 — Faults and Labels", [
    ["Inject nine physical fault types", "Soiling, partial shading, bypass-diode short, increased series resistance, open circuit, pump failure, reduced coolant flow, contact loss and sensor faults are injected into the physics, then the outputs are recomputed through the single-diode model with measurement noise (2 % on current and power, 0.5 % on voltage)."],
    ["Label only what is physically visible", "A record is labelled faulty from the moment the fault actually changes a measurement (effective onset), and night records stay normal. The test set holds 179 fault episodes across 10 replicates."],
  ]],
  ["PHASE 3 — The Three Models", [
    ["Model B — expected behaviour (LSTM)", "From the last 4 h of weather, inlet temperature and time of day, a 2-layer LSTM predicts T2, the outlet–inlet rise, T4, PV power and PVT power. Residuals are standardised within irradiance bins so one threshold (3 σ) works at any sun level."],
    ["Model C — anomaly score (LSTM autoencoder)", "Trained on healthy data only, it reconstructs 2-h windows of 33 features; a high reconstruction error means the rig is behaving in a way it has not seen. Thresholds are the 95th and 99th percentiles of validation error."],
    ["Model A — fault classifier (XGBoost)", "76 features (raw signals, physics residuals, rolling statistics, stuck-sensor checks) feed a class-weighted XGBoost tuned with 40 Optuna trials; Random Forest and SMOTE were compared and not kept. TreeSHAP gives the evidence behind each diagnosis."],
  ]],
  ["PHASE 4 — Decision Layer and Evaluation", [
    ["Fuse the models with persistence rules", "A fault needs Model A's class plus agreement from Model B or C for 30 min; an unrecognised fault needs B and C together for 1 h; anything else held for 1 h is a warning. Settings were tuned to 0.3 false alarms per day on fault-free validation data."],
    ["Test against each model alone", "On the test streams the twin found 93 % of episodes at 0.34 false alarms per day. A matched false-alarm McNemar test with Holm correction, detection–false-alarm curves, five training seeds and 1 % / 5 % noise runs check that the result holds."],
    ["Track slow degradation", "A daily performance index (measured ÷ expected energy) feeds a CUSUM chart; a 1 % loss is detected within 3–5 days in simulation."],
  ]],
  ["PHASE 5 — Deployment", [
    ["Export the models for serving", "Models B and C are exported to ONNX and Model A to XGBoost JSON, so the server needs no PyTorch. Hosted scores match the offline twin to within 0.00002."],
    ["Host the twin", "A FastAPI service on Render receives 15-min records at <code>/api/ingest</code> (device token), scores them, stores readings, outputs and alerts in Neon Postgres, and serves this dashboard. Until the rig sensors are installed, a replay of the 2019 test data with injected faults drives it."],
    ["Connect the rig", "A Raspberry Pi on the Griffin rig reads the added electrical and flow sensors with the existing ones and posts each record; the twin then runs on live data and alerts can be confirmed or rejected after inspection."],
  ]],
];
function steps() {
  let n = 0;
  $("steps").innerHTML = STEPS.map(([title, list]) => `<div class="section-title">${title}</div><div class="card mb">` +
    list.map(([h, p]) => `<div class="step"><div class="step-num">${++n}</div><div class="step-body"><h4>${h}</h4><p>${p}</p></div></div>`).join("") + "</div>").join("");
}

// ═════════════ refresh loop ═════════════
async function refresh() {
  const dev = encodeURIComponent($("device").value), h = $("hours").value;
  try {
    const [S, rows, latest, al] = await Promise.all([get(`/api/summary?device_id=${dev}`), get(`/api/series?device_id=${dev}&hours=${h}`),
      get(`/api/latest?device_id=${dev}`), get(`/api/alerts?device_id=${dev}&limit=200`)]);
    overview(S, latest, al); realtime(rows, latest); faults(S, al); degradation(S);
  } catch (e) {
    $("liveBadge").classList.add("off");
    $("liveText").textContent = "Waking the server (about a minute)…";
  }
}

async function init() {
  steps();
  try { R = await (await fetch("results.json")).json(); } catch (e) { R = null; }
  if (R) {
    models();
    $("kRecall").textContent = pct(R.twin.single.twin.recall, 1);
    $("kRecallSub").textContent = `${R.test_episodes} episodes · ${fmt(R.twin.single.twin.false_alarms_per_day, 2)} false alarms/day`;
  }
  const sel = $("device");
  try {
    const devs = await get("/api/devices");
    const ids = devs.length ? devs.map((d) => d.device_id) : ["replay-2019"];
    if (!ids.includes("replay-2019")) ids.push("replay-2019");
    ids.forEach((id) => sel.add(new Option(id === "replay-2019" ? "Replay: 2019 test data" : "Live: " + id, id)));
    const hl = await get("/health");
    $("health").textContent = `API online · ${hl.readings.toLocaleString()} readings stored`;
  } catch (e) { sel.add(new Option("Replay: 2019 test data", "replay-2019")); $("health").textContent = "API asleep or unreachable; retrying"; }
  sel.onchange = refresh; $("hours").onchange = refresh;
  refresh(); setInterval(refresh, 30000);
}
init();
