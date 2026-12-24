"use strict";
const id = name => document.getElementById(name);
const controls = document.querySelectorAll(".switch button");
const cases = (name, clock) => DATA.rows.filter(row =>
  row.case + Math.round(row.dt_s * 1e6) === name && row.clock_qubits === Number(clock));
const fmt = n => n.toLocaleString("en-US");
const mV = v => (v * 1000).toLocaleString("en-US", {maximumSignificantDigits: 4});

function plotEnergize() {
  const run = DATA.energize;
  const svg = id("energize");
  function draw(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  }
  const x = t => 42 + 9.3 * t;
  const y = v => 98 - 0.195 * v;
  const label = {fill:"#bcd3dc"};
  for (const v of [-400, -200, 0, 200, 400]) {
    draw("line", {x1:x(0), x2:x(50), y1:y(v), y2:y(v), stroke:v ? "#385770" : "#69869b"});
    draw("text", {...label, x:35, y:y(v)+4, "text-anchor":"end"}, v);
  }
  for (const v of [-run.sourcePeak, run.sourcePeak]) {
    draw("line", {x1:x(0), x2:x(50), y1:y(v), y2:y(v), stroke:"#9fb9c6", "stroke-dasharray":"3 4"});
  }
  for (let t = 0; t <= 50; t += 10) {
    draw("text", {...label, x:x(t), y:206, "text-anchor":t === 50 ? "end" : "middle"}, t === 50 ? "50 ms" : t);
  }
  ["A", "B", "C"].forEach((phase, j) => {
    const points = run.kv[j].map((v, i) => x(i * run.stepMs).toFixed(2) + "," + y(v).toFixed(2));
    draw("polyline", {points:points.join(" "), fill:"none", stroke:["#64e9d1", "#ffc570", "#ccafff"][j],
      "stroke-width":1.7, "stroke-linejoin":"round", "stroke-dasharray":["none", "7 3", "2 2"][j]});
    id("peak" + phase).textContent = run.peaks[j].toFixed(2) + " pu";
  });
}
plotEnergize();

function plot(clock) {
  controls.forEach(button => button.setAttribute("aria-pressed", String(button.textContent === clock)));
  const row = cases("line20", clock).find(r => r.method === "unrefined");
  id("luPeak").textContent = row.lu_peak_v.toFixed(3) + " V";
  id("hPeak").textContent = row.peak_v.toFixed(3) + " V";
  id("hErr").textContent = mV(row.max_error_v) + " mV";

  const svg = id("trace");
  svg.replaceChildren();
  function draw(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  }
  const x = t => 35 + 94 * t;
  const y = v => 164 - 92 * v;
  const label = {fill:"#bcd3dc","text-anchor":"end"};
  for (let i = 0; i <= 4; i++) {
    const v = i * .4;
    draw("line",{x1:x(0), x2:x(5), y1:y(v), y2:y(v), stroke:"#385770"});
    draw("text",{...label, x:27, y:y(v)+4}, v.toFixed(1));
  }
  for (let i = 0; i <= 5; i++) {
    draw("line",{x1:x(i), x2:x(i), y1:y(-.16), y2:y(1.6), stroke:"#34516a"});
    draw("text",{...label, x:x(i)+4, y:202}, i === 5 ? "5 ms" : i);
  }
  for (const name of ["lu", clock]) {
    const points = DATA.traces[name].map((v, i) => x(i / 50).toFixed(2) + "," + y(v).toFixed(3));
    draw("polyline", {points:points.join(" "), fill:"none", stroke:name === "lu" ? "#64e9d1" : "#ffc570",
      "stroke-width":2.6, "stroke-linejoin":"round", "stroke-dasharray":name === "lu" ? "none" : "7 4"});
  }
}
controls.forEach(button => button.addEventListener("click", () => plot(button.textContent)));
plot("5");

function plotInverter() {
  const load = id("invLoad").value;
  const run = DATA.inverter[load];
  const view = Number(id("invView").value);
  const labels = view === 0 ? ["AB", "BC", "CA"] : ["A", "B", "C"];
  const svg = id("inverterTrace");
  svg.replaceChildren();
  svg.setAttribute("aria-label", (view ? "Line" : "Winding") + " currents with " + load +
    " ohms in AB, from 20 to 40 milliseconds");
  const rms = id("invRms");
  rms.replaceChildren();
  const x = t => 36 + 25.5 * (t - 20);
  const limit = view ? 20 : 12;
  const y = i => 109 - 93 * i / limit;
  const colors = ["#64e9d1", "#ffc570", "#ccafff"];
  function draw(tag, attrs, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) element.setAttribute(k, v);
    if (text !== undefined) element.textContent = text;
    svg.append(element);
  }
  for (let k = -2; k <= 2; k++) {
    const value = k * limit / 2;
    draw("line", {x1:x(20), x2:x(40), y1:y(value), y2:y(value), stroke:k ? "#36546a" : "#69869b"});
    draw("text", {x:28, y:y(value)+4, fill:"#c7dce4", "text-anchor":"end"}, value);
  }
  for (let t = 20; t <= 40; t += 4) {
    draw("text", {x:x(t), y:225, fill:"#c7dce4", "text-anchor":"middle"}, t === 40 ? "40 ms" : t);
  }
  labels.forEach((label, j) => {
    id("leg"+"ABC"[j]).textContent = label;
    const points = run.samples.map(s => x(s[0]).toFixed(3)+","+y(s[1+view+j]).toFixed(3));
    draw("polyline", {points:points.join(" "), stroke:colors[j], fill:"none", "stroke-width":1.9,
      "stroke-linejoin":"round", "stroke-dasharray":["none","7 3","2 2"][j]});
    const item = document.createElement("div");
    const name = document.createElement("small");
    name.textContent = label + " RMS";
    const value = document.createElement("strong");
    value.textContent = run.rms[view+j].toFixed(3) + " A";
    value.style.color = colors[j];
    item.append(name, value);
    rms.append(item);
  });
  const lineC = run.rms[5].toFixed(3) + " A RMS";
  id("invSummary").textContent = load === "6"
    ? "The three winding currents sum to zero within numerical precision. Line C carries " +
      lineC + ". Try lowering the AB resistance."
    : "The circulating component rises to " + run.circulating.toFixed(3) +
      " A RMS. The current changes in CA and BC cancel in their difference, so line C still carries " +
      lineC + " in this model.";
}
["invLoad","invView"].forEach(name => id(name).addEventListener("change", plotInverter));
plotInverter();

function plotFault() {
  const study = DATA.fault;
  const run = study.cases[id("faultStep").value];
  const error = id("faultPlot").value === "error";
  const svg = id("faultTrace");
  svg.replaceChildren();
  const label = error ? "Absolute error (V)" : "Load voltage (V)";
  svg.setAttribute("aria-label", label + " over 20 ms with the fault from 8.01 to 12.01 ms");
  id("faultUnits").textContent = label;
  id("faultLU").textContent = error ? "LU vs continuous" : "Sparse LU";
  id("faultExact").hidden = error;
  id("faultPeak").textContent = run.peak.toFixed(3) + " V";
  id("spiceDelta").textContent = run.spice.toFixed(3) + " V";
  id("solverDelta").textContent = (run.solver * 1e6).toFixed(3) + " µV";
  const max = error ? 1.6 : 80;
  const x = t => 38 + 25.5 * t;
  const y = v => 178 - 155 * v / max;
  function draw(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
  }
  draw("rect", {x:x(study.start), y:19, width:x(study.stop)-x(study.start), height:159, fill:"#633e37"});
  const text = {fill:"#c7dce4", "text-anchor":"middle"};
  draw("text",{...text, x:x(10), y:14, fill:"#ffc5a9"}, "Fault");
  for (let k = 0; k <= 4; k++) {
    const v = max*k/4;
    draw("line",{x1:x(0), x2:x(20), y1:y(v), y2:y(v), stroke:"#3e5b70"});
    draw("text",{...text,x:29,y:y(v)+4,"text-anchor":"end"}, v.toFixed(error ? 1 : 0));
  }
  for (let t = 0; t <= 20; t += 4) {
    draw("text",{...text, x:x(t), y:200}, t === 20 ? "20 ms" : t);
  }
  for (const index of error ? [1] : [1,2]) {
    const points = run.samples.map(s => {
      const value = error ? Math.abs(s[1] - s[2]) : s[index];
      return x(s[0]).toFixed(3) + "," + y(value).toFixed(3);
    });
    draw("polyline",{points:points.join(" "), fill:"none", stroke:index === 1 ? "#64e9d1" : "#ffc570",
      "stroke-width":2.25,"stroke-linejoin":"round","stroke-dasharray":index === 1 ? "none" : "6 4"});
  }
  const largest = Math.max(...run.samples.map(s => Math.abs(s[1] - s[2])));
  id("faultNote").textContent = "Across " + fmt(run.samples.length - 1) +
    " intervals, the largest difference between LU and the continuous solution was " +
    largest.toFixed(3) + " V. The 1 mV target applies only to the linear solver on this grid.";
}
["faultStep","faultPlot"].forEach(name => id(name).addEventListener("change", plotFault));
plotFault();

function compare() {
  const rows = cases(id("case").value, id("clock").value);
  const labels = {unrefined:"No correction", fixed_2:"Two corrections", adaptive:"Adaptive"};
  const body = id("summary");
  body.replaceChildren();
  for (const [key, name] of Object.entries(labels)) {
    const r = rows.find(row => row.method === key);
    const tr = body.insertRow();
    for (const value of [name, mV(r.max_error_v), mV(r.bound_v), fmt(r.logical_calls)]) {
      tr.insertCell().textContent = value;
    }
  }
  const adaptive = rows.find(row => row.method === "adaptive");
  const fixed = rows.find(row => row.method === "fixed_2");
  const delta = adaptive.logical_calls - fixed.logical_calls;
  const fixedResult = fixed.max_error_v > fixed.target_v
    ? "Two fixed corrections left a maximum error of " + mV(fixed.max_error_v) + " mV."
    : fixed.bound_v > fixed.target_v
      ? "Two fixed corrections also kept the observed error below 1 mV, though their bound exceeded the target."
      : "Both strategies kept the error bound below 1 mV.";
  id("insight").textContent = "Adaptive refinement met the 1 mV target using " +
    fmt(Math.abs(delta)) + (delta < 0 ? " fewer" : " more") + (Math.abs(delta) === 1 ? " call" : " calls") +
    " than two fixed corrections. " + fixedResult;

  const pair = DATA.scaling.filter(r => r.case + Math.round(r.dt_s * 1e6) === id("case").value
    && r.clock_qubits === Number(id("clock").value));
  const [base, scaled] = ["none", "diagonal"].map(name => pair.find(r => r.scaling === name));
  const table = id("paired");
  table.replaceChildren();
  for (const row of [base, scaled]) {
    const tr = table.insertRow();
    for (const value of [row === base ? "Original" : "Scaled", row.condition.toFixed(2),
                         mV(row.error), fmt(row.calls), fmt(Math.round(row.attempts))]) {
      tr.insertCell().textContent = value;
    }
  }
  function change(a, b) {
    const pct = 100 * (b / a - 1);
    return Math.abs(pct) < .05 ? "changed by less than 0.05%" :
      (pct < 0 ? "fell by " : "rose by ") + Math.abs(pct).toFixed(1) + "%";
  }
  id("scalingNote").textContent = "With scaling, logical calls " + change(base.calls, scaled.calls)
    + " and estimated attempts " + change(base.attempts, scaled.attempts)
    + ". Both runs met the 1 mV solver target.";
}
["case","clock"].forEach(name => id(name).addEventListener("change", compare));
compare();

function compareGrid() {
  const name = id("gridName").value;
  const flow = id("gridFlow").value;
  const rows = DATA.networks.filter(r => r.case === name && r.flow === flow);
  const sample = rows.find(r => r.method === "schur_hhl_12");
  const labels = {
    lu:"Sparse LU", schur_lu:"Schur + LU", schur_hhl_6:"Hybrid · 6 clock qubits",
    schur_hhl_12:"Hybrid · 12 clock qubits", direct_12:"Direct · 12 clock qubits",
    direct_18_r4:"Direct · 18 bits, 4 corrections", direct_18_r8:"Direct · 18 bits, 8 corrections",
    direct_19_r4:"Direct · 19 bits, 4 corrections"
  };
  id("gridOrder").textContent = fmt(sample.matrix_size);
  id("gridInterior").textContent = fmt(sample.eliminated_size);
  id("gridSmall").textContent = fmt(sample.retained_size);
  const note = flow === "ac" ? "Dilation takes the reduced Jacobian from 8 to 16 dimensions."
    : "The reduced DC system goes directly to signed HHL.";
  id("gridDetail").textContent = note + " The model uses " + sample.total_qubits
    + " qubits in total. The eliminated block required " + (sample.setup_rhs + sample.solve_rhs)
    + " LU solves and up to " + fmt(Math.round(sample.factor_bytes / 1024)) + " KiB for its factors.";
  const table = id("gridRows");
  table.replaceChildren();
  for (const row of rows) {
    const tr = table.insertRow();
    if (row === sample) tr.className = "focus-row";
    const fields = [labels[row.method], row.mismatch_pu.toExponential(2),
                    row.met ? "Met" : "Missed", row.quantum_calls ?? "–",
                    (row.median_s * 1000).toFixed(2)];
    for (const [i, value] of fields.entries()) {
      const cell = tr.insertCell();
      cell.textContent = value;
      if (i === 2 && !row.met) cell.className = "missed";
    }
  }
}
["gridName", "gridFlow"].forEach(field => id(field).addEventListener("change", compareGrid));
compareGrid();

function compareReadout() {
  const step = Number(id("sampleStep").value), clock = Number(id("sampleClock").value);
  const rows = DATA.readout.filter(r => r.step === step && r.clock_qubits === clock);
  const selection = rows.filter(r => r.shots === Number(id("sampleShots").value));
  const names = {ideal:"Ideal", flips:"2% flips", aer:"Gates + flips"};
  const reference = selection[0].lu_v;
  const noisy = selection.find(r => r.channel === "aer");
  const bias = v => (Math.abs(v) < .00005 ? "0.0" : (v * 1000).toFixed(1)) + " mV";
  id("sampleLU").textContent = reference.toFixed(4) + " V";
  id("sampleClockBias").textContent = bias(noisy.ideal_v - reference);
  id("sampleNoiseBias").textContent = bias(noisy.mean_v - noisy.ideal_v);

  // Keep each time point on a fixed scale as the budget changes.
  const lo = Math.floor(10 * Math.min(reference, ...rows.map(r => r.lo_v))) / 10;
  const hi = Math.ceil(10 * Math.max(reference, ...rows.map(r => r.hi_v))) / 10;
  intervalPlot(selection, names, "readoutTrace", "sampleRows", lo, hi, reference);
}
["sampleStep", "sampleClock", "sampleShots"].forEach(name =>
  id(name).addEventListener("change", compareReadout));
compareReadout();

function compareDevices() {
  const sign = Number(id("deviceSign").value), seed = Number(id("deviceSeed").value);
  const rows = DATA.hardware.filter(r => r.sign === sign && r.seed === seed);
  const names = {fake_lima:"Lima · 2021", fake_manila:"Manila · 2024"};
  const {exact, ideal_v} = rows[0];
  id("deviceExact").textContent = exact.toFixed(4) + " V";
  id("deviceLU").textContent = ideal_v.toFixed(4) + " V";
  id("deviceError").textContent = (1000 * Math.abs(ideal_v - exact)).toFixed(2) + " mV";
  intervalPlot(rows, names, "deviceTrace", "deviceRows", sign > 0 ? .4 : -.8,
               sign > 0 ? .8 : -.4, ideal_v, exact);
  id("deviceNote").textContent = "Shift from ideal HHL to the noisy model mean — " +
    rows.map(r => names[r.channel].split(" ")[0] + " " + (1000 * (r.mean_v - ideal_v)).toFixed(1)
      + " mV").join(", ") + ".";
}
["deviceSign", "deviceSeed"].forEach(name => id(name).addEventListener("change", compareDevices));
compareDevices();
function compareMitigation() {
  const backend = id("mitBackend").value;
  const report = DATA.mitigation;
  const group = backend === "both" ? report.by_noise : report.by_backend[backend];
  const entry = group[id("mitNoise").value];
  const raw = entry.paired_raw_mae_v, corrected = entry.corrected_mae_v;
  for (const [name, value] of [["Raw", raw], ["Corrected", corrected]]) {
    id("mae" + name).style.width = (100 * value / .150) + "%";
    id("mae" + name + "Text").textContent = (value * 1000).toFixed(1) + " mV";
  }
  id("mitChange").textContent = (100 * (1 - corrected / raw)).toFixed(1)
    + "% lower mean error at equal shot count";
  id("mitOutcome").textContent = "Calibration reduced error in " + entry.improved
    + " of " + entry.rows + " comparisons and increased it in " + entry.worse
    + ". The individual 95% intervals included the target in " + entry.target_in_interval
    + " of " + entry.rows + " cases.";
}
["mitBackend", "mitNoise"].forEach(name => id(name).addEventListener("change", compareMitigation));
compareMitigation();
id("meshCheck").textContent = "The hybrid solver met the 10⁻⁸ pu target on four standard cases and nine perturbed meshes in both AC and DC studies. The largest active branch flow difference from PYPOWER was "
  + DATA.meshMaxMW.toExponential(2) + " MW.";

function intervalPlot(selection, names, plotId, tableId, lo, hi, reference, exact) {
  const x = v => 142 + 447 * (v - lo) / (hi - lo);
  const svg = id(plotId);
  svg.replaceChildren();
  function draw(tag, attrs, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text !== undefined) el.textContent = text;
    svg.append(el);
  }
  for (let i = 0; i <= 4; i++) {
    const v = lo + i * (hi - lo) / 4;
    draw("line",{x1:x(v), x2:x(v), y1:12, y2:154, stroke:"#37566d"});
    draw("text",{x:x(v), y:179, fill:"#c7dce4","text-anchor":"middle"},v.toFixed(3));
  }
  draw("line",{x1:x(reference), x2:x(reference), y1:9, y2:154, stroke:"#64e9d1","stroke-width":2});
  if (exact !== undefined) {
    draw("line",{x1:x(exact),x2:x(exact),y1:9,y2:154,stroke:"#ccafff","stroke-width":3,"stroke-dasharray":"3 5"});
  }
  const table = id(tableId);
  table.replaceChildren();
  selection.forEach((r,i) => {
    const y = exact === undefined ? 32 + i * 50 : 52 + i * 72;
    if (exact !== undefined) {
      draw("rect",{x:x(r.mean_v)-4,y:y-21,width:8,height:8,fill:"none",stroke:"white",
                    transform:"rotate(45 " + x(r.mean_v) + " " + (y-17) + ")"});
    }
    draw("text",{x:0, y:y+5, fill:"#e0edf2"},names[r.channel]);
    draw("line",{x1:x(r.lo_v),x2:x(r.hi_v),y1:y,y2:y,stroke:"#ffc570","stroke-width":3});
    for (const v of [r.lo_v,r.hi_v]) {
      draw("line",{x1:x(v),x2:x(v),y1:y-7,y2:y+7,stroke:"#ffc570","stroke-width":2});
    }
    draw("circle",{cx:x(r.estimate_v),cy:y,r:5,fill:"#ffc570"});
    const tr = table.insertRow();
    for (const value of [names[r.channel], ...(r.zeros === undefined ? [] : [fmt(r.zeros)]), r.mean_v.toFixed(4), r.estimate_v.toFixed(4),
                         "[" + r.lo_v.toFixed(4) + ", " + r.hi_v.toFixed(4) + "]"]) {
      tr.insertCell().textContent = value;
    }
  });
}
document.querySelectorAll("pre").forEach(block => {
  const code = block.querySelector("code");
  const button = document.createElement("button");
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
    window.setTimeout(() => { button.textContent = "Copy"; }, 2200);
  });
  block.append(button);
});
const pages = Array.from(document.querySelectorAll("aside a"));
function markSection() {
  const visible = pages.filter(a => document.querySelector(a.hash).getBoundingClientRect().top <= 160);
  const current = window.scrollY + window.innerHeight >= document.body.offsetHeight - 3
    ? pages[pages.length-1] : visible[visible.length-1] || pages[0];
  pages.forEach(a => a === current ? a.setAttribute("aria-current", "location") : a.removeAttribute("aria-current"));
}
window.addEventListener("scroll", markSection, {passive:true});
markSection();
