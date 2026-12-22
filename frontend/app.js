// Smart Waste Classification - frontend logic.
// Talks to the FastAPI backend: /health, /predict, /history, /stats.

const API = "http://127.0.0.1:8000";
const HISTORY_LIMIT = 100; // the most /history returns in one request
const LOW_CONFIDENCE = 60;

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const ADVICE = {
  cardboard: "Flatten the box and keep it dry. Greasy cardboard usually can't be recycled.",
  glass: "Rinse bottles and jars. Wrap broken glass before you handle it.",
  metal: "Empty and rinse cans before recycling.",
  paper: "Keep it clean and dry. Used tissues belong in the trash.",
  plastic: "Empty and rinse it. Which plastics are accepted depends on the local recycler.",
  trash: "This one is not recyclable. Put it in general waste.",
};

const $ = (id) => document.getElementById(id);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (n) => `${Number(n).toFixed(1)}%`;
const color = (name) => (CLASSES.includes(name) ? `--c:var(--${name})` : "--c:var(--ink-2)");
// The backend stores UTC, but SQLite drops the time zone, so add it back.
const toDate = (s) => new Date(/Z$|[+-]\d\d:\d\d$/.test(s) ? s : s + "Z");
const when = (s) => toDate(s).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });

const state = { health: null, history: [], stats: { total_predictions: 0, categories: {} }, session: [], current: null, busy: false, training: null, metric: "validation_accuracy" };

// ---------- Small helpers ----------

async function request(path, options) {
  let response;
  try { response = await fetch(API + path, options); }
  catch { throw new Error("The backend is not reachable. Start it, then try again."); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : `The backend returned error ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

let toastTimer;
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 4500);
}

// The backend keeps no images, so small thumbnails stay in this browser only.
const thumbs = {
  all() { try { return JSON.parse(localStorage.getItem("thumbs")) || {}; } catch { return {}; } },
  save(map) { try { localStorage.setItem("thumbs", JSON.stringify(map)); } catch { /* storage is full or off */ } },
  add(id, filename, src) {
    const map = this.all();
    map[id] = { filename, src };
    Object.keys(map).map(Number).sort((a, b) => b - a).slice(HISTORY_LIMIT).forEach((old) => delete map[old]);
    this.save(map);
  },
  remove(id) { const map = this.all(); delete map[id]; this.save(map); },
};

async function makeThumb(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 96;
  const side = Math.min(image.naturalWidth, image.naturalHeight);
  canvas.getContext("2d").drawImage(image, (image.naturalWidth - side) / 2, (image.naturalHeight - side) / 2, side, side, 0, 0, 96, 96);
  return canvas.toDataURL("image/jpeg", 0.75);
}

// ---------- Loading data ----------

async function refresh() {
  try { state.health = await request("/health"); }
  catch { state.health = null; }
  if (state.health) {
    try {
      const [history, stats] = await Promise.all([request(`/history?limit=${HISTORY_LIMIT}`), request("/stats")]);
      state.history = history.history;
      state.stats = stats;
    } catch (error) { toast(error.message); }
  }
  render();
}

async function loadTraining() {
  try {
    const response = await fetch("/api/training");
    state.training = response.ok ? await response.json() : null;
  } catch { state.training = null; }
  renderTraining();
  renderSamples();
  renderTest();
}

function render() {
  renderStatus();
  renderBins($("binsA"));
  renderResult();
  renderDashboard();
  renderHistory();
}

function renderStatus() {
  const { health } = state;
  const ready = health?.model_loaded;
  $("status").dataset.s = ready ? "ready" : "off";
  $("status").querySelector("span").textContent = ready ? "Model ready" : health ? "Model missing" : "Backend off";
  $("notice").hidden = Boolean(ready);
  if (ready) return;
  $("notice").innerHTML = health
    ? `<h2>The trained model could not be loaded</h2><p>Put the real <code>resnet18_waste.pth</code> (about 45 MB) in <code>backend/models</code>, then restart the backend. A file of about 133 bytes is only a Git LFS pointer, not the model.</p>`
    : `<h2>The backend is not running</h2><p>Close this app and run <code>python frontend.py</code> from the project folder. If the backend still does not start, that window lists what to install. The first start can take up to a minute; this page keeps checking.</p>`;
}

// ---------- Bins ----------

function renderBins(host) {
  const counts = state.stats.categories;
  const total = state.stats.total_predictions;
  const max = Math.max(1, ...CLASSES.map((name) => counts[name] || 0));
  if (!host.children.length) {
    host.innerHTML = CLASSES.map((name) => `
      <button class="bin" type="button" data-bin="${name}" style="${color(name)}">
        <svg viewBox="0 0 120 142" aria-hidden="true">
          <clipPath id="${host.id}-${name}"><path d="M15 32h90l-9 98H24z"/></clipPath>
          <path class="shell" d="M15 32h90l-9 98H24z"/>
          <rect class="fill" x="10" y="132" width="100" height="100" clip-path="url(#${host.id}-${name})"/>
          <path class="shell" style="fill:none" d="M15 32h90l-9 98H24z"/>
          <path class="lid" d="M8 20h104v10H8zM46 12h28v8H46z"/>
          <circle class="wheel" cx="34" cy="133" r="8"/><circle class="wheel" cx="86" cy="133" r="8"/>
        </svg><b>${cap(name)}</b><small></small>
      </button>`).join("");
  }
  for (const bin of host.children) {
    const count = counts[bin.dataset.bin] || 0;
    bin.querySelector(".fill").style.y = `${132 - (count / max) * 86}px`;
    bin.querySelector("small").textContent = total ? `${count} (${Math.round((count / total) * 100)}%)` : "Empty";
    bin.title = `Show ${bin.dataset.bin} in History`;
  }
}

function dropIntoBin(name, src) {
  const bin = $("binsA").querySelector(`[data-bin="${name}"]`);
  const from = $("preview").getBoundingClientRect();
  if (!bin || !from.width || matchMedia("(prefers-reduced-motion: reduce)").matches) return Promise.resolve();
  const to = bin.querySelector("svg").getBoundingClientRect();
  const image = Object.assign(new Image(), { src, className: "falling", alt: "" });
  const size = 72;
  image.style.cssText = `width:${size}px;height:${size}px;left:${from.left + from.width / 2 - size / 2}px;top:${from.top + from.height / 2 - size / 2}px`;
  document.body.append(image);
  bin.classList.add("open");
  const dx = to.left + to.width / 2 - (from.left + from.width / 2);
  const dy = to.top + to.height * 0.3 - (from.top + from.height / 2);
  const motion = image.animate([
    { transform: "none", easing: "cubic-bezier(.3,0,.6,1)" },
    { transform: `translate(${dx}px,${dy - 90}px) rotate(12deg)`, offset: 0.65, easing: "cubic-bezier(.5,0,1,.6)" },
    { transform: `translate(${dx}px,${dy}px) rotate(20deg) scale(.45)`, opacity: 0.2 },
  ], { duration: 850 });
  return motion.finished.catch(() => {}).then(() => { image.remove(); bin.classList.remove("open"); });
}

// ---------- Classify ----------

async function classify(files, truth) {
  const images = [...files].filter((file) => file.type.startsWith("image/"));
  if (!images.length) return toast("Choose an image file, such as a JPG or PNG.");
  if (state.busy) return toast("Wait for the current photos to finish.");
  state.busy = true;
  $("choose").disabled = $("camera").disabled = true;

  for (const file of images) {
    const item = { filename: file.name || "photo.png", url: URL.createObjectURL(file), status: "working", truth };
    state.session.unshift(item);
    show(item);
    if (file.size > 10 * 1024 * 1024) {
      item.status = "failed";
      item.error = "This photo is larger than 10 MB. Choose a smaller one.";
    } else {
      const form = new FormData();
      form.append("file", file, item.filename);
      try {
        Object.assign(item, await request("/predict", { method: "POST", body: form }), { status: "done" });
        try { item.thumb = await makeThumb(item.url); thumbs.add(item.id, item.filename, item.thumb); } catch { /* preview only */ }
      } catch (error) {
        item.status = "failed";
        item.error = error.status === 503 ? "The trained model is not loaded, so this photo was not classified." : error.message;
      }
    }
    show(item);
    if (item.status === "done") {
      await dropIntoBin(item.prediction, item.thumb || item.url);
      await refresh();
    }
  }
  state.busy = false;
  $("choose").disabled = $("camera").disabled = false;
}

function show(item) {
  state.current = item;
  $("preview").src = item.url;
  $("preview").alt = item.filename;
  $("preview").hidden = false;
  $("dropText").hidden = true;
  renderResult();
}

function renderResult() {
  const item = state.current;
  if (!item) {
    $("result").innerHTML = `<div class="idle"><h2>The answer appears here</h2><p>You will see the material, how confident the model is, and its score for every class. A single item on a plain background works best.</p></div>`;
  } else if (item.status === "working") {
    $("result").innerHTML = `<div class="idle"><h2>Looking at the photo</h2><p>${esc(item.filename)}</p></div>`;
  } else if (item.status === "failed") {
    $("result").innerHTML = `<div class="idle"><h2>Not classified</h2><p>${esc(item.error)}</p><p class="fname">${esc(item.filename)}</p></div>`;
  } else {
    const scores = Object.entries(item.probabilities).sort((a, b) => b[1] - a[1]);
    $("result").innerHTML = `
      <div class="verdict" style="${color(item.prediction)}"><b>${esc(cap(item.prediction))}</b><span>${pct(item.confidence)}</span></div>
      ${item.truth ? `<p class="truth">${item.truth === item.prediction ? "Correct." : "Wrong."} The label in the dataset is ${item.truth}.</p>` : ""}
      ${item.confidence < LOW_CONFIDENCE ? `<p class="unsure">The model is not sure. It could also be ${esc(scores[1][0])}.</p>` : ""}
      <p class="advice">${esc(ADVICE[item.prediction] || "")}</p>
      <div class="scores">${scores.map(([name, value]) => `
        <div class="score" style="${color(name)}"><span>${esc(cap(name))}</span><span class="track"><i style="width:${value}%"></i></span><span class="num">${pct(value)}</span></div>`).join("")}</div>
      <p class="fname">${esc(item.filename)}</p>`;
  }
  $("batch").hidden = state.session.length < 2;
  $("batch").innerHTML = state.session.map((s, i) => `
    <button type="button" data-i="${i}" aria-pressed="${s === item}" style="${s.prediction ? color(s.prediction) : ""}"><img src="${s.url}" alt="${esc(s.filename)}"><span>${s.prediction ? esc(cap(s.prediction)) : s.status === "working" ? "Working" : "Failed"}</span></button>`).join("");
}

function renderSamples() {
  const samples = state.training?.samples || [];
  $("samples").hidden = !samples.length;
  $("samples").innerHTML = `<h2>No photo to hand? Try one from the test set</h2><p class="note">The model never saw these in training. It gets 10 of the 12 right, close to its overall test accuracy.</p>
    <div class="sample-row">${samples.map((s) => `<button type="button" data-sample="${esc(s.file)}" aria-label="Classify ${esc(s.file)}"><img src="samples/${esc(s.file)}" alt="" loading="lazy"></button>`).join("")}</div>`;
}

async function trySample(file) {
  if (state.busy) return toast("Wait for the current photos to finish.");
  const sample = state.training.samples.find((s) => s.file === file);
  const blob = await (await fetch(`samples/${file}`)).blob();
  scrollTo({ top: 0, behavior: "smooth" });
  classify([new File([blob], file, { type: "image/jpeg" })], sample.label);
}

// ---------- Dashboard ----------

function renderDashboard() {
  const rows = state.history;
  const total = state.stats.total_predictions;
  if (!total) {
    $("dashLead").textContent = "What this app has sorted, and how well the model does on photos it never saw.";
    $("dashBody").innerHTML = `<div class="empty"><h2>Nothing sorted yet</h2><p>Classify a few photos and this space fills in with counts, trends and confidence.</p><a class="btn" href="#classify">Classify a photo</a></div>`;
    return;
  }
  $("dashLead").textContent = total > rows.length
    ? `The bins and total count all ${total} items. Everything else uses the latest ${rows.length}.`
    : "Everything the model has sorted so far.";

  const average = (list) => list.reduce((sum, r) => sum + r.confidence, 0) / list.length;
  const [topName] = Object.entries(state.stats.categories).sort((a, b) => b[1] - a[1])[0];
  const low = rows.filter((r) => r.confidence < LOW_CONFIDENCE).length;

  $("dashBody").innerHTML = `
    <dl class="facts">
      <div><dt>Items sorted</dt><dd>${total}</dd></div>
      <div><dt>Most common</dt><dd>${esc(cap(topName))}</dd></div>
      <div><dt>Average confidence</dt><dd>${pct(average(rows))}</dd></div>
      <div><dt>Worth a second look</dt><dd>${low}</dd></div>
    </dl>
    <div id="binsB" class="bins"></div>
    <p class="note">The fullest bin has the most items, and the others are drawn in proportion. Select a bin to see its photos.</p>
    <div class="charts">
      <div class="panel"><h2>Items sorted per day</h2><p class="note">Last 14 days</p>${dailyChart(rows)}</div>
      <div class="panel"><h2>Average confidence by material</h2><p class="note">How sure the model is, not how often it is right</p>
        <div class="hbars">${CLASSES.map((name) => {
          const list = rows.filter((r) => r.prediction === name);
          const value = list.length ? average(list) : 0;
          return `<div class="hbar" style="${color(name)}" data-tip="${cap(name)}: ${list.length ? `${pct(value)} across ${list.length} items` : "no items yet"}"><span>${cap(name)}</span><span class="track">${list.length ? `<i style="width:${value}%"></i>` : ""}</span><span class="num">${list.length ? pct(value) : "None"}</span></div>`;
        }).join("")}</div></div>
      <div class="panel wide"><h2>How confident were the answers?</h2><p class="note">Yellow bars are below ${LOW_CONFIDENCE}%. Check those items by eye.</p>${confidenceChart(rows)}</div>
    </div>`;
  renderBins($("binsB"));
}

// Results on test.csv, saved by test_model.py.
function renderTest() {
  const test = state.training?.test;
  if (!test) { $("testBody").innerHTML = ""; return; }
  const names = test.classes;
  const recall = names.map((name, i) => {
    const count = test.matrix[i].reduce((a, b) => a + b, 0);
    return { name, count, right: test.matrix[i][i], value: (100 * test.matrix[i][i]) / count };
  });
  const ranked = [...recall].sort((a, b) => b.value - a.value);
  const best = ranked[0], worst = ranked[ranked.length - 1];
  let mix = { count: 0 };
  test.matrix.forEach((row, i) => row.forEach((count, j) => { if (i !== j && count > mix.count) mix = { count, from: names[i], to: names[j] }; }));

  $("testBody").innerHTML = `
    <h2 class="section">How good is the model?</h2>
    <p class="note">${test.model} on the ${test.total} test photos, which were kept out of training.</p>
    <dl class="facts">
      <div><dt>Test accuracy</dt><dd>${pct(test.accuracy)}</dd></div>
      <div><dt>Correct answers</dt><dd>${test.correct} of ${test.total}</dd></div>
      <div><dt>Best at</dt><dd>${cap(best.name)}</dd></div>
      <div><dt>Weakest at</dt><dd>${cap(worst.name)}</dd></div>
    </dl>
    <div class="charts test">
      <div class="panel"><h2>What it gets right and what it mixes up</h2>
        <p class="note">Its most common mistake is calling ${mix.from} ${mix.to} (${mix.count} photos).</p>
        <div class="scroll"><table class="matrix"><thead><tr><th>Actual</th>${names.map((n) => `<th>${cap(n)}</th>`).join("")}</tr></thead>
        <tbody>${test.matrix.map((row, i) => `<tr><th>${cap(names[i])}</th>${row.map((count, j) => {
          const share = count / recall[i].count;
          return `<td class="${share > 0.5 ? "deep" : ""}" style="--s:${Math.round(share * 100)}%" data-tip="${count} of ${recall[i].count} ${names[i]} photos were called ${names[j]}">${count || ""}</td>`;
        }).join("")}</tr>`).join("")}</tbody></table></div>
        <p class="note under">Columns show the model's answer. Darker means a larger share of the row.</p></div>
      <div class="panel"><h2>Correct answers by material</h2><p class="note">Share of each material's test photos</p>
        <div class="hbars">${recall.map((r) => `<div class="hbar" style="${color(r.name)}" data-tip="${cap(r.name)}: ${r.right} of ${r.count} correct"><span>${cap(r.name)}</span><span class="track"><i style="width:${r.value}%"></i></span><span class="num">${pct(r.value)}</span></div>`).join("")}</div>
        <p class="note under">When confidence was below ${test.unsure.below}%, the model was right ${test.unsure.correct} times out of ${test.unsure.count}.</p></div>
    </div>`;
}

function niceMax(n) {
  const steps = [4, 8, 12, 20, 40, 60, 80, 100];
  return steps.find((s) => s >= n) || Math.ceil(n / 100) * 100;
}

function columnChart(items, width, height, describe) {
  const left = 34, bottom = 26, top = 18;
  const max = niceMax(Math.max(...items.map((i) => i.value)));
  const y = (v) => top + (height - top - bottom) * (1 - v / max);
  const slot = (width - left) / items.length;
  const bar = Math.min(44, slot * 0.66);
  const peak = Math.max(...items.map((i) => i.value));
  let out = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(describe)}">`;
  for (const tick of [max / 2, max]) out += `<line class="grid" x1="${left}" x2="${width}" y1="${y(tick)}" y2="${y(tick)}"/><text x="${left - 8}" y="${y(tick) + 5}" text-anchor="end">${tick}</text>`;
  items.forEach((item, i) => {
    const x = left + slot * i + (slot - bar) / 2;
    const h = y(0) - y(item.value);
    const r = Math.min(4, h);
    out += `<rect class="hit" x="${left + slot * i}" y="${top}" width="${slot}" height="${height - top - bottom}" data-tip="${esc(item.tip)}"/>`;
    if (item.value) out += `<path class="col ${item.low ? "low" : ""}" pointer-events="none" d="M${x} ${y(0)}v${-(h - r)}q0 ${-r} ${r} ${-r}h${bar - 2 * r}q${r} 0 ${r} ${r}v${h - r}z"/>`;
    if (item.value && i === items.findIndex((x) => x.value === peak)) out += `<text class="strong" x="${x + bar / 2}" y="${y(item.value) - 5}" text-anchor="middle" pointer-events="none">${item.value}</text>`;
    if (item.label) out += `<text x="${x + bar / 2}" y="${height - 6}" text-anchor="middle">${item.label}</text>`;
  });
  return `${out}<line class="base" x1="${left}" x2="${width}" y1="${y(0)}" y2="${y(0)}"/></svg>`;
}

function dailyChart(rows) {
  const days = [...Array(14)].map((_, i) => {
    const day = new Date();
    day.setHours(12, 0, 0, 0);
    day.setDate(day.getDate() - 13 + i);
    return day;
  });
  const items = days.map((day, i) => {
    const list = rows.filter((r) => toDate(r.created_at).toDateString() === day.toDateString());
    const name = day.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
    const parts = CLASSES.map((c) => [c, list.filter((r) => r.prediction === c).length]).filter(([, n]) => n);
    return { value: list.length, label: (13 - i) % 3 ? "" : name, tip: [`${name}: ${list.length} sorted`, ...parts.map(([c, n]) => `${cap(c)} ${n}`)].join("\n") };
  });
  return columnChart(items, 640, 250, "Items sorted per day over the last 14 days");
}

function confidenceChart(rows) {
  const items = [...Array(10)].map((_, i) => {
    const from = i * 10;
    const count = rows.filter((r) => Math.min(9, Math.floor(r.confidence / 10)) === i).length;
    return { value: count, label: `${from}-${from + 10}%`, tip: `${from}-${from + 10}% confident: ${count} items`, low: from < LOW_CONFIDENCE };
  });
  return columnChart(items, 1080, 230, "Number of items in each confidence range");
}

// ---------- History ----------

function visibleRows() {
  const text = $("search").value.trim().toLowerCase();
  const material = $("filter").value;
  const order = { new: (a, b) => b.id - a.id, old: (a, b) => a.id - b.id, low: (a, b) => a.confidence - b.confidence, high: (a, b) => b.confidence - a.confidence };
  return state.history
    .filter((r) => (!material || r.prediction === material) && r.filename.toLowerCase().includes(text))
    .sort(order[$("sort").value]);
}

function renderHistory() {
  const rows = visibleRows();
  const saved = thumbs.all();
  const total = state.stats.total_predictions;
  $("export").disabled = !rows.length;
  $("histLead").textContent = total > HISTORY_LIMIT ? `The latest ${HISTORY_LIMIT} of ${total} results.` : "Every photo the model has classified.";
  if (!rows.length) {
    $("histBody").innerHTML = `<div class="empty"><h2>${state.history.length ? "No results match" : "No results yet"}</h2><p>${state.history.length ? "Try another name or choose all materials." : "Photos you classify are listed here."}</p></div>`;
    return;
  }
  $("histBody").innerHTML = `<div class="scroll"><table>
    <thead><tr><th>Photo</th><th>Material</th><th class="num">Confidence</th><th>Sorted on</th><th><span hidden>Delete</span></th></tr></thead>
    <tbody>${rows.map((r) => {
      const thumb = saved[r.id]?.filename === r.filename ? `<img class="thumb" src="${esc(saved[r.id].src)}" alt="">` : `<span class="thumb"></span>`;
      return `<tr><td><div class="item">${thumb}${esc(r.filename)}</div></td><td><span class="mat" style="${color(r.prediction)}">${esc(cap(r.prediction))}</span></td><td class="num">${pct(r.confidence)}</td><td class="when">${when(r.created_at)}</td><td class="num"><button class="link" type="button" data-del="${r.id}" aria-label="Delete ${esc(r.filename)}">Delete</button></td></tr>`;
    }).join("")}</tbody></table></div>`;
}

function exportCsv() {
  // A leading apostrophe stops Excel from running a file name as a formula.
  const cell = (v) => `"${String(v).replace(/^[=+\-@]/, "'$&").replace(/"/g, '""')}"`;
  const lines = [["id", "filename", "prediction", "confidence", "created_at"], ...visibleRows().map((r) => [r.id, r.filename, r.prediction, r.confidence, toDate(r.created_at).toISOString()])];
  const url = URL.createObjectURL(new Blob(["\ufeff" + lines.map((l) => l.map(cell).join(",")).join("\r\n")], { type: "text/csv" }));
  Object.assign(document.createElement("a"), { href: url, download: "waste-history.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

let deleting = null;
async function deleteRow() {
  $("delDialog").close();
  try {
    await request(`/history/${deleting}`, { method: "DELETE" });
    thumbs.remove(deleting);
    toast("Result deleted.");
  } catch (error) { toast(error.message); }
  refresh();
}

// ---------- Training ----------

// These settings come from train.py, train_resnet.py and train_resnet_optuna.py.
const MODELS = [
  { run: "CNN-Baseline", file: "waste_cnn", name: "Custom CNN", text: "Three convolution blocks trained from scratch. The baseline.", rate: "0.001" },
  { run: "ResNet18-Transfer-Learning", file: "resnet18_waste", name: "ResNet18", text: "Pretrained on ImageNet, only the last layer retrained. The backend uses this one.", rate: "0.001" },
  { run: "ResNet18-Optuna-Best-LR", file: "resnet18_optuna", name: "ResNet18 tuned", text: "The same network, with the learning rate chosen by Optuna.", rate: "0.000361" },
];
const RUN_COLORS = ["--metal", "--cardboard", "--glass"];
const METRICS = { validation_accuracy: "Validation accuracy", train_accuracy: "Training accuracy", train_loss: "Training loss" };
const WEIGHTS = { ready: "Ready", pointer: "Git LFS pointer only", missing: "Not in folder" };

const bestAccuracy = (run) => {
  const values = [...(run.metrics.best_validation_accuracy || []), ...(run.metrics.validation_accuracy || [])].map(([, v]) => v);
  return values.length ? Math.max(...values) : null;
};

function renderTraining() {
  const data = state.training;
  const runs = data?.runs || [];
  const latest = MODELS.map((m) => runs.filter((r) => r.name === m.run).pop());
  const scores = latest.map((run) => (run ? bestAccuracy(run) : null));
  const top = Math.max(...scores.map((s) => s ?? -1));
  const trials = runs.filter((r) => !MODELS.some((m) => m.run === r.name) && Number(r.params.learning_rate) && bestAccuracy(r) != null);
  $("trainLead").textContent = top < 0 ? "Three models trained on the same six classes." : `${MODELS[scores.indexOf(top)].name} did best, with ${pct(top)} of validation photos correct.${scores[1] != null && scores[2] != null && scores[2] < scores[1] ? ` The learning rate picked by Optuna reached ${pct(scores[2])}, so tuning did not beat the first choice.` : ""}`;
  const cards = MODELS.map((m, i) => {
    const best = latest[i] && bestAccuracy(latest[i]);
    return `<div class="model ${best != null && best === top ? "top" : ""}"><h2>${m.name}</h2><p>${m.text}</p><dl>
      <dt>Learning rate</dt><dd>${m.rate}</dd><dt>Epochs</dt><dd>10</dd><dt>Batch size</dt><dd>32</dd>
      <dt>Training time</dt><dd>${latest[i]?.minutes ? `${Math.round(latest[i].minutes)} min` : "Not logged"}</dd>
      <dt>Best validation accuracy</dt><dd>${best == null ? "No run found" : pct(best)}</dd>
      <dt>Weights file</dt><dd>${WEIGHTS[data?.weights[m.file]] || "Unknown"}</dd></dl></div>`;
  }).join("");

  let rest;
  if (!runs.length) {
    const reason = data?.error ? `The MLflow results could not be read: ${esc(data.error)}` : "Copy <code>mlflow.db</code> (or the <code>mlruns</code> folder) from the computer where you trained into the project folder, then reload. Running the training scripts here creates it too.";
    rest = `<div class="empty"><h2>No MLflow results in this folder</h2><p>${reason}</p></div>`;
  } else {
    const series = MODELS.map((m, i) => ({ name: m.name, color: RUN_COLORS[i], points: latest[i]?.metrics[state.metric] || [] })).filter((s) => s.points.length);
    rest = `<div class="stack"><div class="panel">
        <div class="panel-head"><div><h2>${METRICS[state.metric]} by epoch</h2><p class="note">Latest run of each model</p></div>
        <div class="seg">${Object.entries(METRICS).map(([key, label]) => `<button type="button" data-metric="${key}" aria-pressed="${key === state.metric}">${label}</button>`).join("")}</div></div>
        ${series.length ? `<div class="legend">${series.map((s) => `<span class="mat" style="--c:var(${s.color})">${s.name}</span>`).join("")}</div>${lineChart(series, state.metric !== "train_loss")}` : `<p class="note">No run logged this metric.</p>`}
      </div>
      ${trials.length ? `<div class="panel"><h2>Optuna's learning rate search</h2><p class="note">Each dot is one ${esc(trials[0].params.epochs || "5")}-epoch trial. The labelled one was used for the tuned model.</p>${trialChart(trials)}</div>` : ""}
      ${datasetTable(data.dataset)}
      <div class="scroll"><table><thead><tr><th>MLflow run</th><th>Model</th><th class="num">Learning rate</th><th class="num">Epochs</th><th class="num">Best validation accuracy</th></tr></thead><tbody>
      ${[...runs].sort((a, b) => (bestAccuracy(b) ?? -1) - (bestAccuracy(a) ?? -1)).map((r) => {
        const rate = Number(r.params.learning_rate);
        const best = bestAccuracy(r);
        return `<tr><td>${esc(r.name)}</td><td>${esc(r.params.model || "Not logged")}</td><td class="num">${rate ? Number(rate.toPrecision(3)) : "Not logged"}</td><td class="num">${esc(r.params.epochs || "Not logged")}</td><td class="num">${best == null ? "Not logged" : pct(best)}</td></tr>`;
      }).join("")}</tbody></table></div></div>`;
  }
  $("trainBody").innerHTML = `<div class="models">${cards}</div>${rest}`;
}

function trialChart(trials) {
  const width = 1080, height = 280, left = 52, right = 60, top = 24, bottom = 46;
  const points = trials.map((r) => ({ name: r.name, rate: Number(r.params.learning_rate), value: bestAccuracy(r) }));
  const best = points.reduce((a, b) => (b.value > a.value ? b : a));
  // Optuna searched from 1e-5 to 1e-2 on a log scale.
  const x = (rate) => left + ((width - left - right) * (Math.log10(rate) + 5)) / 3;
  const y = (v) => top + (height - top - bottom) * (1 - v / 100);
  let out = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Validation accuracy for each learning rate tried">`;
  for (const v of [0, 25, 50, 75, 100]) out += `<line class="${v ? "grid" : "base"}" x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${v}%</text>`;
  for (const rate of ["0.00001", "0.0001", "0.001", "0.01"]) out += `<text x="${x(+rate)}" y="${height - 24}" text-anchor="middle">${rate}</text>`;
  out += `<text x="${(left + width - right) / 2}" y="${height - 4}" text-anchor="middle">Learning rate (log scale)</text>`;
  for (const p of points) out += `<circle cx="${x(p.rate)}" cy="${y(p.value)}" r="7" fill="var(${p === best ? "--glass" : "--ink-2"})" stroke="var(--surface)" stroke-width="2"/><circle class="hit" cx="${x(p.rate)}" cy="${y(p.value)}" r="16" data-tip="${esc(`${p.name}\nLearning rate ${Number(p.rate.toPrecision(3))}\nValidation accuracy ${pct(p.value)}`)}"/>`;
  return `${out}<text class="strong" x="${x(best.rate) + 14}" y="${y(best.value) - 8}">${Number(best.rate.toPrecision(3))} reached ${pct(best.value)}</text></svg>`;
}

function datasetTable(dataset) {
  if (!dataset) return "";
  const rows = CLASSES.filter((c) => dataset[c]).map((name) => ({ name, ...dataset[name], total: dataset[name].train + dataset[name].validation + dataset[name].test }));
  const sum = (key) => rows.reduce((n, r) => n + r[key], 0);
  const max = Math.max(...rows.map((r) => r.total));
  const few = rows.reduce((a, b) => (b.total < a.total ? b : a));
  return `<div class="panel"><h2>The dataset: ${sum("total").toLocaleString("en")} photos</h2><p class="note">${cap(few.name)} has the fewest photos, only ${few.total}, which gives the model less to learn from.</p>
    <div class="scroll"><table class="data"><thead><tr><th>Material</th><th>All photos</th><th class="num">Training</th><th class="num">Validation</th><th class="num">Test</th></tr></thead><tbody>
    ${rows.map((r) => `<tr style="${color(r.name)}"><td>${cap(r.name)}</td><td><span class="bar-cell"><span class="track"><i style="width:${(100 * r.total) / max}%"></i></span><span class="num">${r.total}</span></span></td><td class="num">${r.train}</td><td class="num">${r.validation}</td><td class="num">${r.test}</td></tr>`).join("")}
    <tr><th>Total</th><th class="num">${sum("total")}</th><th class="num">${sum("train")}</th><th class="num">${sum("validation")}</th><th class="num">${sum("test")}</th></tr></tbody></table></div></div>`;
}

function lineChart(series, percent) {
  const width = 1080, height = 330, left = 52, right = 16, top = 14, bottom = 42;
  const all = series.flatMap((s) => s.points);
  const values = all.map(([, v]) => v);
  const last = Math.max(...all.map(([s]) => s));
  const first = Math.min(...all.map(([s]) => s));
  const low = percent ? Math.max(0, Math.floor((Math.min(...values) - 2) / 10) * 10) : 0;
  const high = percent ? Math.min(100, Math.ceil((Math.max(...values) + 1) / 10) * 10) : Math.ceil(Math.max(...values) * 2) / 2 || 1;
  const x = (s) => left + (width - left - right) * (last === first ? 0.5 : (s - first) / (last - first));
  const y = (v) => top + (height - top - bottom) * (1 - (v - low) / (high - low || 1));
  const format = (v) => (percent ? pct(v) : v.toFixed(3));
  let out = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Line chart by epoch">`;
  for (let i = 0; i <= 4; i++) {
    const v = low + ((high - low) * i) / 4;
    out += `<line class="${i ? "grid" : "base"}" x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 9}" y="${y(v) + 5}" text-anchor="end">${percent ? `${+v.toFixed(1)}%` : +v.toFixed(2)}</text>`;
  }
  const steps = [...new Set(all.map(([s]) => s))].sort((a, b) => a - b);
  const every = Math.ceil(steps.length / 12);
  steps.forEach((s, i) => { if (i % every === 0) out += `<text x="${x(s)}" y="${height - 22}" text-anchor="middle">${s}</text>`; });
  out += `<text x="${(left + width) / 2}" y="${height - 3}" text-anchor="middle">Epoch</text>`;
  for (const s of series) {
    const at = s.points.map(([step, v]) => [x(step), y(v)]);
    out += `<polyline fill="none" stroke="var(${s.color})" stroke-width="2.5" stroke-linejoin="round" points="${at.map((p) => p.join()).join(" ")}"/>`;
    out += at.map(([a, b]) => `<circle cx="${a}" cy="${b}" r="4" fill="var(${s.color})" stroke="var(--surface)" stroke-width="2"/>`).join("");
  }
  const slot = (width - left - right) / Math.max(1, steps.length - 1);
  for (const step of steps) {
    const lines = series.map((s) => [s.name, s.points.find(([p]) => p === step)]).filter(([, p]) => p).map(([name, p]) => `${name} ${format(p[1])}`);
    out += `<rect class="hit" x="${x(step) - slot / 2}" y="${top}" width="${slot}" height="${height - top - bottom}" data-tip="${esc([`Epoch ${step}`, ...lines].join("\n"))}"/>`;
  }
  return `${out}</svg>`;
}

// ---------- Navigation and events ----------

function route() {
  const page = ["classify", "dashboard", "history", "training"].find((p) => `#${p}` === location.hash) || "classify";
  document.querySelectorAll(".page").forEach((el) => (el.hidden = el.id !== `page-${page}`));
  document.querySelectorAll("nav a").forEach((a) => (a.hash === `#${page}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  document.title = `${cap(page)} | Smart Waste Classification`;
  scrollTo(0, 0);
}

$("filter").innerHTML = `<option value="">All materials</option>${CLASSES.map((c) => `<option value="${c}">${cap(c)}</option>`).join("")}`;
$("choose").onclick = () => $("file").click();
$("file").onchange = (e) => { const files = [...e.target.files]; e.target.value = ""; if (files.length) classify(files); };
$("status").onclick = () => refresh();
$("export").onclick = exportCsv;
["search", "filter", "sort"].forEach((id) => $(id).addEventListener("input", renderHistory));

$("theme").onclick = () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch { /* not saved */ }
};

const drop = $("drop");
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => e.preventDefault());
drop.addEventListener("dragover", () => drop.classList.add("over"));
drop.addEventListener("dragleave", (e) => { if (!drop.contains(e.relatedTarget)) drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => { drop.classList.remove("over"); if (e.dataTransfer.files.length) classify(e.dataTransfer.files); });
addEventListener("paste", (e) => {
  if (e.clipboardData.files.length) { location.hash = "classify"; classify(e.clipboardData.files); }
});

document.addEventListener("click", (e) => {
  const bin = e.target.closest("[data-bin]");
  const batch = e.target.closest("[data-i]");
  const del = e.target.closest("[data-del]");
  const metric = e.target.closest("[data-metric]");
  const sample = e.target.closest("[data-sample]");
  if (bin) { $("filter").value = bin.dataset.bin; $("search").value = ""; renderHistory(); location.hash = "history"; }
  if (batch && !state.busy) show(state.session[batch.dataset.i]);
  if (sample) trySample(sample.dataset.sample).catch(() => toast("That photo could not be opened."));
  if (metric) { state.metric = metric.dataset.metric; renderTraining(); }
  if (del) {
    deleting = Number(del.dataset.del);
    const row = state.history.find((r) => r.id === deleting);
    $("delText").textContent = `${row.filename} (${row.prediction}) will be removed from the history and the dashboard. This can't be undone.`;
    $("delDialog").showModal();
  }
});
$("delYes").onclick = deleteRow;
$("delNo").onclick = () => $("delDialog").close();

addEventListener("pointermove", (e) => {
  const text = e.target.closest?.("[data-tip]")?.dataset.tip;
  const tip = $("tip");
  tip.hidden = !text;
  if (!text) return;
  tip.textContent = text;
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.max(8, e.clientY - tip.offsetHeight - 12)}px`;
});

let stream;
$("camera").onclick = async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    $("video").srcObject = stream;
    $("camDialog").showModal();
  } catch { toast("The camera is not available. Allow camera access in the browser, or choose a photo."); }
};
$("camClose").onclick = () => $("camDialog").close();
$("camDialog").addEventListener("close", () => stream?.getTracks().forEach((t) => t.stop()));
$("snap").onclick = () => {
  const video = $("video");
  if (!video.videoWidth) return;
  const canvas = Object.assign(document.createElement("canvas"), { width: video.videoWidth, height: video.videoHeight });
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    $("camDialog").close();
    classify([new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" })]);
  }, "image/jpeg", 0.92);
};

addEventListener("hashchange", route);
route();
render();
refresh();
loadTraining();
// Keep checking while the backend is still starting.
setInterval(() => { if (!state.health && !state.busy) refresh(); }, 4000);
