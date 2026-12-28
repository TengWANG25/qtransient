// Charts and tables of the page with the quantum solvers. data.js has the recorded results.
"use strict";
const id = name => document.getElementById(name);
// A typographic minus sign, but none in exponents
const minus = value => String(value).replace(/(^|[ (])-(?=\d)/g, "$1−");
function addRow(table, values) {
  const row = table.insertRow();
  values.forEach((value, k) => {
    const cell = row.insertCell();
    cell.textContent = minus(value);
    if (k) cell.className = "num";
  });
  return row;
}
const controls = document.querySelectorAll(".switch button");
const cases = (name, clock) => DATA.rows.filter(row =>
  row.case + Math.round(row.dt_s * 1e6) === name && row.clock_qubits === Number(clock));
const fmt = n => n.toLocaleString("en-US");
const mV = v => (v * 1000).toLocaleString("en-US", {maximumSignificantDigits: 4});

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
    if (text !== undefined) node.textContent = minus(text);
    svg.append(node);
  }
  const x = t => 35 + 94 * t;
  const y = v => 164 - 92 * v;
  const label = {fill:"#000","text-anchor":"end"};
  for (let i = 0; i <= 4; i++) {
    const v = i * .4;
    draw("line",{x1:x(0), x2:x(5), y1:y(v), y2:y(v), stroke:"#d5d5d5"});
    draw("text",{...label, x:27, y:y(v)+4}, v.toFixed(1));
  }
  for (let i = 0; i <= 5; i++) {
    draw("line",{x1:x(i), x2:x(i), y1:y(-.16), y2:y(1.6), stroke:"#e6e6e6"});
    draw("text",{...label, x:x(i)+4, y:202}, i === 5 ? "5 ms" : i);
  }
  for (const name of ["lu", clock]) {
    const points = DATA.traces[name].map((v, i) => x(i / 50).toFixed(2) + "," + y(v).toFixed(3));
    draw("polyline", {points:points.join(" "), fill:"none", stroke:name === "lu" ? "#2068b2" : "#c24712",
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
  const colors = ["#2068b2", "#c24712", "#007a6f"];
  function draw(tag, attrs, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) element.setAttribute(k, v);
    if (text !== undefined) element.textContent = minus(text);
    svg.append(element);
  }
  for (let k = -2; k <= 2; k++) {
    const value = k * limit / 2;
    draw("line", {x1:x(20), x2:x(40), y1:y(value), y2:y(value), stroke:k ? "#d5d5d5" : "#777"});
    draw("text", {x:28, y:y(value)+4, fill:"#000", "text-anchor":"end"}, value);
  }
  for (let t = 20; t <= 40; t += 4) {
    draw("text", {x:x(t), y:225, fill:"#000", "text-anchor":"middle"}, t === 40 ? "40 ms" : t);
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
  const lineC = run.rms[5].toFixed(3) + "\u00a0A RMS";
  id("invSummary").textContent = load === "6"
    ? "The currents of the windings add up to zero. Line C carries " + lineC + "."
    : "A current of " + run.circulating.toFixed(3) + "\u00a0A RMS circulates in the delta. The currents of BC and CA " +
      "change by the same amount, so line C still carries " + lineC + ".";
}
["invLoad","invView"].forEach(name => id(name).addEventListener("change", plotInverter));
plotInverter();

function plotFault() {
  const study = DATA.fault;
  const run = study.cases[id("faultStep").value];
  const error = id("faultPlot").value === "error";
  const svg = id("faultTrace");
  svg.replaceChildren();
  const label = error ? "Error (V)" : "Load voltage (V)";
  svg.setAttribute("aria-label", label + " over 20 ms with the fault from 8.01 to 12.01 ms");
  id("faultUnits").textContent = label;
  id("faultLU").textContent = error ? "LU against the continuous solution" : "Sparse LU";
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
    if (text !== undefined) node.textContent = minus(text);
    svg.append(node);
  }
  draw("rect", {x:x(study.start), y:19, width:x(study.stop)-x(study.start), height:159, fill:"#eee"});
  const text = {fill:"#000", "text-anchor":"middle"};
  draw("text",{...text, x:x(10), y:14, fill:"#000"}, "Fault");
  for (let k = 0; k <= 4; k++) {
    const v = max*k/4;
    draw("line",{x1:x(0), x2:x(20), y1:y(v), y2:y(v), stroke:"#d5d5d5"});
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
    draw("polyline",{points:points.join(" "), fill:"none", stroke:index === 1 ? "#2068b2" : "#c24712",
      "stroke-width":2.25,"stroke-linejoin":"round","stroke-dasharray":index === 1 ? "none" : "6 4"});
  }
  const largest = Math.max(...run.samples.map(s => Math.abs(s[1] - s[2])));
  id("faultNote").textContent = "In " + fmt(run.samples.length - 1) +
    " steps the largest difference between sparse LU and the continuous solution is " + largest.toFixed(3) + "\u00a0V.";
}
["faultStep","faultPlot"].forEach(name => id(name).addEventListener("change", plotFault));
plotFault();

function compare() {
  const rows = cases(id("case").value, id("clock").value);
  const labels = {unrefined:"No correction", fixed_2:"Two corrections", adaptive:"As many as needed"};
  const body = id("summary");
  body.replaceChildren();
  for (const [key, name] of Object.entries(labels)) {
    const r = rows.find(row => row.method === key);
    addRow(body, [name, mV(r.max_error_v), mV(r.bound_v), fmt(r.logical_calls)]);
  }
  const adaptive = rows.find(row => row.method === "adaptive");
  const fixed = rows.find(row => row.method === "fixed_2");
  const delta = adaptive.logical_calls - fixed.logical_calls;
  const fixedResult = fixed.max_error_v > fixed.target_v
    ? "Two corrections leave an error of up to " + mV(fixed.max_error_v) + " mV."
    : fixed.bound_v > fixed.target_v
      ? "Two corrections also keep the error below 1 mV, but their bound does not guarantee it."
      : "Both strategies keep the bound below 1 mV.";
  id("insight").textContent = "With as many corrections as needed the run stays within 1 mV and takes " +
    fmt(Math.abs(delta)) + (delta < 0 ? " fewer" : " more") + (Math.abs(delta) === 1 ? " call" : " calls") +
    " than with two in every step. " + fixedResult;

  const pair = DATA.scaling.filter(r => r.case + Math.round(r.dt_s * 1e6) === id("case").value
    && r.clock_qubits === Number(id("clock").value));
  const [base, scaled] = ["none", "diagonal"].map(name => pair.find(r => r.scaling === name));
  const table = id("paired");
  table.replaceChildren();
  for (const row of [base, scaled]) {
    addRow(table, [row === base ? "Original" : "Scaled", row.condition.toFixed(2),
                   mV(row.error), fmt(row.calls), fmt(Math.round(row.attempts))]);
  }
  function change(a, b) {
    const pct = 100 * (b / a - 1);
    return Math.abs(pct) < .05 ? "changes by less than 0.05 %" :
      (pct < 0 ? "falls by " : "rises by ") + Math.abs(pct).toFixed(1) + "\u00a0%";
  }
  id("scalingNote").textContent = "With scaling the number of calls " + change(base.calls, scaled.calls)
    + ", and the number of attempts " + change(base.attempts, scaled.attempts)
    + ". Both runs stay within 1 mV.";
}
["case","clock"].forEach(name => id(name).addEventListener("change", compare));
compare();

function compareGrid() {
  const name = id("gridName").value;
  const flow = id("gridFlow").value;
  const rows = DATA.networks.filter(r => r.case === name && r.flow === flow);
  const sample = rows.find(r => r.method === "schur_hhl_12");
  const labels = {
    lu:"Sparse LU", schur_lu:"Elimination, then LU", schur_hhl_6:"Elimination, then HHL with 6 clock qubits",
    schur_hhl_12:"Elimination, then HHL with 12 clock qubits", direct_12:"HHL with 12 clock qubits",
    direct_18_r4:"HHL with 18 clock qubits", direct_18_r8:"HHL with 18 clock qubits, up to 8 corrections",
    direct_19_r4:"HHL with 19 clock qubits"
  };
  id("gridOrder").textContent = fmt(sample.matrix_size);
  id("gridInterior").textContent = fmt(sample.eliminated_size);
  id("gridSmall").textContent = fmt(sample.retained_size);
  const note = flow === "ac" ? "The reduced Jacobian is not symmetric, so HHL solves a system with 16 unknowns"
    : "HHL solves the reduced system directly";
  id("gridDetail").textContent = note + " and uses " + sample.total_qubits
    + " qubits in total. The elimination takes " + (sample.setup_rhs + sample.solve_rhs)
    + " solves with sparse LU and up to " + fmt(Math.round(sample.factor_bytes / 1024)) + " KiB for its factors.";
  const table = id("gridRows");
  table.replaceChildren();
  for (const row of rows) {
    const tr = addRow(table, [labels[row.method], row.mismatch_pu.toExponential(2), row.met ? "met" : "missed",
                              row.quantum_calls ?? "none", (row.median_s * 1000).toFixed(2)]);
    if (row === sample) tr.className = "focus-row";
    tr.cells[2].className = row.met ? "" : "missed";
  }
}
["gridName", "gridFlow"].forEach(field => id(field).addEventListener("change", compareGrid));
compareGrid();

function compareReadout() {
  const step = Number(id("sampleStep").value), clock = Number(id("sampleClock").value);
  const rows = DATA.readout.filter(r => r.step === step && r.clock_qubits === clock);
  const selection = rows.filter(r => r.shots === Number(id("sampleShots").value));
  const names = {ideal:"Ideal", flips:"2 % bit flips", aer:"Gates and flips"};
  const reference = selection[0].lu_v;
  const noisy = selection.find(r => r.channel === "aer");
  const bias = v => (Math.abs(v) < .00005 ? "0.0" : minus((v * 1000).toFixed(1))) + " mV";
  id("sampleLU").textContent = minus(reference.toFixed(4)) + " V";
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
  const names = {fake_lima:"Lima, 2021", fake_manila:"Manila, 2024"};
  const {exact, ideal_v} = rows[0];
  id("deviceExact").textContent = minus(exact.toFixed(4)) + " V";
  id("deviceLU").textContent = minus(ideal_v.toFixed(4)) + " V";
  id("deviceError").textContent = (1000 * Math.abs(ideal_v - exact)).toFixed(2) + " mV";
  intervalPlot(rows, names, "deviceTrace", "deviceRows", sign > 0 ? .4 : -.8,
               sign > 0 ? .8 : -.4, ideal_v, exact);
  id("deviceNote").textContent = "The noise shifts the mean by " +
    rows.map(r => minus((1000 * (r.mean_v - ideal_v)).toFixed(1)) + "\u00a0mV with the data of "
      + names[r.channel].split(",")[0]).join(" and by ") + ".";
}
["deviceSign", "deviceSeed"].forEach(name => id(name).addEventListener("change", compareDevices));
compareDevices();
id("meshCheck").textContent = "On four IEEE cases and nine meshes with random changes, the active power on every branch agrees with PYPOWER to within "
  + DATA.meshMaxMW.toExponential(1) + " MW, for AC and DC.";

function intervalPlot(selection, names, plotId, tableId, lo, hi, reference, exact) {
  const x = v => 142 + 447 * (v - lo) / (hi - lo);
  const svg = id(plotId);
  svg.replaceChildren();
  function draw(tag, attrs, text) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text !== undefined) el.textContent = minus(text);
    svg.append(el);
  }
  for (let i = 0; i <= 4; i++) {
    const v = lo + i * (hi - lo) / 4;
    draw("line",{x1:x(v), x2:x(v), y1:12, y2:154, stroke:"#d5d5d5"});
    draw("text",{x:x(v), y:179, fill:"#000","text-anchor":"middle"},v.toFixed(3));
  }
  draw("line",{x1:x(reference), x2:x(reference), y1:9, y2:154, stroke:"#2068b2","stroke-width":2});
  if (exact !== undefined) {
    draw("line",{x1:x(exact),x2:x(exact),y1:9,y2:154,stroke:"#007a6f","stroke-width":3,"stroke-dasharray":"3 5"});
  }
  const table = id(tableId);
  table.replaceChildren();
  selection.forEach((r,i) => {
    const y = exact === undefined ? 32 + i * 50 : 52 + i * 72;
    if (exact !== undefined) {
      draw("rect",{x:x(r.mean_v)-4,y:y-21,width:8,height:8,fill:"none",stroke:"#000",
                    transform:"rotate(45 " + x(r.mean_v) + " " + (y-17) + ")"});
    }
    draw("text",{x:0, y:y+5, fill:"#000"},names[r.channel]);
    draw("line",{x1:x(r.lo_v),x2:x(r.hi_v),y1:y,y2:y,stroke:"#c24712","stroke-width":3});
    for (const v of [r.lo_v,r.hi_v]) {
      draw("line",{x1:x(v),x2:x(v),y1:y-7,y2:y+7,stroke:"#c24712","stroke-width":2});
    }
    draw("circle",{cx:x(r.estimate_v),cy:y,r:5,fill:"#c24712"});
    addRow(table, [names[r.channel], ...(r.zeros === undefined ? [] : [fmt(r.zeros)]), r.mean_v.toFixed(4),
                   r.estimate_v.toFixed(4), r.lo_v.toFixed(4) + " to " + r.hi_v.toFixed(4)]);
  });
}
