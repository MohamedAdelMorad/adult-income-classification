// Front-end for the Income Prediction project interface.
const state = { meta: null, current: 1, done: new Set(), busy: false };

const $ = (sel) => document.querySelector(sel);
const STEP_TITLES = [
  "Load the uncleaned dataset",
  "Initial visualisation",
  "Preprocessing and cleaning",
  "Visualisation after preprocessing",
  "Apply the ML model",
  "Evaluate and discuss",
];

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid == null) continue;
    node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

function setStatus(text, isError = false) {
  const box = $("#status");
  if (!text) { box.classList.add("hidden"); return; }
  box.className = "status" + (isError ? " error" : "");
  box.textContent = text;
}

function buildRail() {
  const list = $("#step-list");
  list.innerHTML = "";
  STEP_TITLES.forEach((title, i) => {
    const n = i + 1;
    const btn = el("button", { class: "rail-item", type: "button", onclick: () => openStep(n) },
      el("span", { class: "num" }, String(n)),
      el("span", { class: "label" }, title));
    btn.dataset.step = String(n);
    list.append(el("li", {}, btn));
  });
}

function markRail(active) {
  document.querySelectorAll(".rail-item[data-step]").forEach((b) => {
    const n = Number(b.dataset.step);
    b.classList.toggle("active", n === active);
    b.classList.toggle("done", state.done.has(n));
  });
  $("#nav-predict").classList.toggle("active", active === "predict");
}

function showPanel(n) {
  state.current = n;
  $("#welcome").classList.add("hidden");
  $("#predict").classList.add("hidden");
  $("#panel").classList.remove("hidden");
  $("#panel-kicker").textContent = `Step ${n} of 6`;
  $("#panel-title").textContent = STEP_TITLES[n - 1];
  $("#panel-lead").textContent = "";
  $("#results").innerHTML = "";
  setStatus("");
  markRail(n);
}

function openStep(n) {
  showPanel(n);
  runStep(n);
}

function renderResults(data) {
  const out = $("#results");
  out.innerHTML = "";
  if (data.lead) $("#panel-lead").textContent = data.lead;

  if (data.bullets && data.bullets.length) {
    out.append(el("ul", { class: "bullets" }, data.bullets.map((b) => el("li", {}, b))));
  }

  (data.tables || []).forEach((t) => {
    const wrap = el("div", { class: "table-wrap" });
    const table = el("table");
    const thead = el("tr", {}, t.columns.map((c) => el("th", {}, c)));
    table.append(el("thead", {}, thead));
    const tbody = el("tbody");
    t.rows.forEach((row) => {
      tbody.append(el("tr", {}, row.map((cell) => {
        const numeric = typeof cell === "number" ||
          (typeof cell === "string" && /^-?[\d,]+(\.\d+)?%?$/.test(cell));
        return el("td", numeric ? { class: "num" } : {}, String(cell));
      })));
    });
    table.append(tbody);
    wrap.append(table);
    const card = el("div", { class: "table-card" }, el("h3", {}, t.title), wrap);
    if (t.note) card.append(el("p", { class: "note" }, t.note));
    out.append(card);
  });

  if (data.figures && data.figures.length) {
    const grid = el("div", { class: "figs" });
    data.figures.forEach((f) => {
      const fig = el("figure", { class: "fig", onclick: () => openLightbox(f) },
        el("img", { src: f.url, alt: f.caption, loading: "lazy" }),
        el("p", {}, f.caption));
      grid.append(fig);
    });
    out.append(grid);
  }
}

async function runStep(n) {
  if (state.busy) return;
  state.busy = true;
  const btn = $("#panel-run");
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = "Working...";
  setStatus(n >= 5 ? "Training the models, this takes a few seconds..." : "Running...");
  try {
    const res = await fetch(`/api/step/${n}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "step failed");
    renderResults(data);
    state.done.add(n);
    markRail(n);
    setStatus("");
  } catch (err) {
    setStatus(`Could not run the step: ${err.message}`, true);
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = label;
  }
}

async function runAll() {
  if (state.busy) return;
  for (let n = 1; n <= 6; n++) {
    showPanel(n);
    await runStep(n);
  }
  setStatus("All six steps finished.");
}

function openLightbox(f) {
  const lb = $("#lightbox");
  lb.querySelector("img").src = f.url;
  lb.querySelector("p").textContent = f.caption;
  lb.classList.remove("hidden");
}
$("#lightbox").addEventListener("click", () => $("#lightbox").classList.add("hidden"));

function buildPredictForm(meta) {
  const form = $("#predict-form");
  form.innerHTML = "";
  const numericDefaults = {
    "age": [18, 90, 38], "capital-gain": [0, 99999, 0], "capital-loss": [0, 4356, 0],
    "hours-per-week": [1, 99, 40],
  };
  meta.fields.numeric.forEach((name) => {
    const [min, max, def] = numericDefaults[name] || [0, 100, 0];
    form.append(el("div", { class: "field" },
      el("label", { for: `f-${name}` }, name),
      el("input", { id: `f-${name}`, name, type: "number", min, max, step: name.startsWith("log") ? "0.01" : "1", value: def })));
  });
  Object.entries(meta.fields.categorical).forEach(([name, options]) => {
    const sel = el("select", { id: `f-${name}`, name },
      options.filter((o) => o !== "Unknown" || name === "workclass").map((o) => el("option", { value: o }, o)));
    const preferred = { "workclass": "Private", "education": "Bachelors", "marital-status": "Married-civ-spouse",
      "occupation": "Prof-specialty", "relationship": "Husband", "race": "White", "sex": "Male",
      "native-country": "United-States" }[name];
    if (preferred) sel.value = preferred;
    form.append(el("div", { class: "field" }, el("label", { for: `f-${name}` }, name), sel));
  });
  form.append(el("div", { class: "form-actions" },
    el("button", { class: "btn primary", type: "submit" }, "Predict income"),
    el("span", { class: "tiny" }, "Random Forest trained on the full cleaned dataset")));
  form.onsubmit = submitPredict;
}

async function submitPredict(ev) {
  ev.preventDefault();
  const payload = {};
  new FormData(ev.target).forEach((v, k) => {
    payload[k] = (k === "workclass" || k === "education" || k === "marital-status" ||
      k === "occupation" || k === "relationship" || k === "race" || k === "sex" ||
      k === "native-country") ? v : Number(v);
  });
  const box = $("#predict-result");
  box.classList.remove("hidden");
  box.innerHTML = "<p>Scoring...</p>";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "prediction failed");
    const pct = (data.probability * 100).toFixed(1);
    box.innerHTML = "";
    box.append(
      el("h3", {}, "Prediction"),
      el("div", { class: "prob" }, `${pct}%`),
      el("p", {}, el("span", { class: `verdict ${data.probability >= 0.5 ? "high" : "low"}` },
        data.probability >= 0.5 ? "Likely above 50K" : "Likely at or below 50K")),
      el("div", { class: "bar" }, el("span", { style: `width:${pct}%` })),
      el("p", { class: "tiny" }, "Probability that this person earns more than 50K a year, " +
        "from the Random Forest trained on the cleaned data."));
  } catch (err) {
    box.innerHTML = "";
    box.append(el("p", {}, `Could not score the record: ${err.message}`));
  }
}

async function boot() {
  buildRail();
  const meta = await (await fetch("/api/meta")).json();
  state.meta = meta;
  $("#dataset-chip").textContent = meta.dataset;
  $("#meta-rows").textContent = meta.rows.toLocaleString();
  $("#meta-cols").textContent = meta.cols;
  buildPredictForm(meta);
  $("#start").onclick = () => openStep(1);
  $("#panel-run").onclick = () => runStep(state.current);
  $("#run-all").onclick = runAll;
  const hash = (location.hash || "").match(/step=(\d)/);
  if (hash) openStep(Number(hash[1]));
  $("#nav-predict").onclick = () => {
    $("#welcome").classList.add("hidden");
    $("#panel").classList.add("hidden");
    $("#predict").classList.remove("hidden");
    markRail("predict");
  };
  if ((location.hash || "") === "#predict") {
    $("#nav-predict").click();
    setTimeout(() => $("#predict-form").requestSubmit(), 500);
  }
}
boot();
