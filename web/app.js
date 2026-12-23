// Chile Fungi ID in the browser: the model runs on the visitor's own device (onnxruntime-web).
// pipeline.js holds the photo -> species steps; this file is the page around them.
//
// Safety rules, also in app/i18n.py: the page never says a mushroom is edible or safe. It always
// shows the "never eat" notice, warns when a deadly species is among the top 3 guesses (with or
// without the place + season prior), and shows only warnings that have a cited source.
import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import { identify, thumbnail, topK, deadlyInTop, NOT_SURE, wholeSentences } from "./pipeline.js";
import { exifHints } from "./exif.js";

const MODELS = { classifier: "models/classifier.onnx" };
const CACHE = "chile-fungi-id-models-v2";  // bump when the model files change

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.wasm.proxy = true;  // run the model in a worker, so the page stays responsive

const $ = (id) => document.getElementById(id);
const [meta, prior, species, { text: TEXT, regions: REGIONS }] = await Promise.all(
  ["meta", "prior", "species", "text"].map((f) => fetch(`data/${f}.json`).then((r) => r.json())));
const UNKNOWN = "?";

let lang = (navigator.languages || [navigator.language]).map((l) => l.slice(0, 2)).find((l) => l in TEXT) || "en";
let photo = null;      // {img, lat, month} of the current photo
let busy = false, again = false;

// --- Text ---------------------------------------------------------------------------------
const t = (key, kw = {}) => TEXT[lang][key].replace(/\{(\w+)\}/g, (_, k) => kw[k] ?? "");
const escape = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// Our own interface strings use a little Markdown; species text from Wikipedia is never put through this.
function md(s) {
  return escape(s).replace(/&lt;(\/?)sub&gt;/g, "<$1sub>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/\[(.+?)\]\((https:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
const pct = (p) => `${Math.round(p * 100)}%`;
const fmtInt = (n) => n.toLocaleString(lang === "es" ? "es-CL" : "en-US");
const el = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };

function relabel() {
  document.documentElement.lang = lang;
  document.title = t("title");
  for (const b of document.querySelectorAll("[data-lang]")) b.setAttribute("aria-pressed", b.dataset.lang === lang);
  $("title").textContent = t("title");
  const model = lang === "en" ? "BioCLIP, fine-tuned on Chilean fungi" : "BioCLIP, ajustado con fotos de hongos de Chile";
  $("intro").innerHTML = md(t("intro", { n: meta.classes.length, top1: pct(meta.test_top1), top5: pct(meta.test_top5),
    photos: fmtInt(meta.test_photos), model }));
  $("never-eat").innerHTML = md(t("never_eat"));
  $("ondevice").textContent = lang === "es"
    ? "Todo corre en tu dispositivo: la foto no sale de tu navegador."
    : "Everything runs on your device: the photo never leaves your browser.";
  $("thinking").textContent = lang === "es" ? "Identificando…" : "Identifying…";
  $("photo-label").textContent = t("photo");
  $("pick").textContent = lang === "es" ? "Elegir foto" : "Choose photo";
  $("drop-hint").textContent = lang === "es" ? "o arrástrala aquí" : "or drop it here";
  $("region-label").textContent = t("region");
  $("month-label").textContent = t("month");
  fillSelect($("region"), [[UNKNOWN, t("unknown")], ...Object.keys(REGIONS).map((r) => [r, r])]);
  fillSelect($("month"), [[UNKNOWN, t("unknown")], ...TEXT[lang].months.map((m, i) => [String(i + 1), m])]);
  $("top5-label").textContent = t("top5");
  $("ref-label").textContent = t("ref_photo");
  $("footer").innerHTML = md(t("footer"));
  if (photo) run(); else $("card").replaceChildren(el("p", { className: "muted", textContent: t("start") }));
}

function fillSelect(sel, options) {
  const keep = sel.value || UNKNOWN;
  sel.replaceChildren(...options.map(([v, label]) => new Option(label, v)));
  sel.value = keep;
}

// --- Model: downloaded once, then kept in the browser's cache ----------------------------------
const loading = {};
const progress = {};

function showProgress() {
  const parts = Object.values(progress);
  if (!parts.length) { $("status").hidden = true; return; }
  const got = parts.reduce((a, p) => a + p.got, 0), total = parts.reduce((a, p) => a + p.total, 0);
  $("status").hidden = false;
  $("status-text").textContent = (lang === "es" ? "Descargando el modelo (solo la primera vez): " : "Downloading the model (first time only): ")
    + `${Math.round(got / 1e6)} / ${Math.round(total / 1e6)} MB`;
  $("status-bar").value = total ? got / total : 0;
}

async function fetchModel(name) {
  const url = new URL(MODELS[name], location.href).href;
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = cache && await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  progress[name] = { got: 0, total };
  const reader = res.body.getReader(), chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    progress[name].got += value.length;
    if (!total) progress[name].total = progress[name].got;
    showProgress();
  }
  const bytes = new Uint8Array(progress[name].got);
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  delete progress[name];
  showProgress();
  if (cache) cache.put(url, new Response(bytes)).catch(() => {});  // full storage: just download next time
  return bytes;
}

function session(name) {
  loading[name] ??= fetchModel(name)
    .then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }))
    .catch((e) => { delete loading[name]; throw e; });
  return loading[name];
}

async function runModel(name, feeds) {
  const s = await session(name);
  const input = {};
  // A copy each time: with proxy on, onnxruntime-web moves the data to its worker and empties the original.
  for (const [k, v] of Object.entries(feeds)) input[k] = new ort.Tensor("float32", v.data.slice(), v.dims);
  const out = await s.run(input);
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, Array.from(v.data, Number)]));
}

// --- Photo in ---------------------------------------------------------------------------------
async function loadPhoto(file) {
  const buffer = await file.arrayBuffer();
  const hints = exifHints(buffer);
  // The browser decodes and turns the photo upright; very large photos are first shrunk to
  // 1000 px here, then to 500 px by pipeline.js, the size of the training photos.
  const probe = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, 1000 / Math.max(probe.width, probe.height));
  const bitmap = scale < 1
    ? await createImageBitmap(file, { imageOrientation: "from-image", resizeWidth: Math.round(probe.width * scale),
      resizeHeight: Math.round(probe.height * scale), resizeQuality: "high" })
    : probe;
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const rgb = new Uint8Array(bitmap.width * bitmap.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  const img = thumbnail({ data: rgb, width: bitmap.width, height: bitmap.height });
  draw($("preview"), img);
  $("preview").hidden = false;
  return { img, ...hints };
}

function draw(canvas, img) {
  canvas.width = img.width; canvas.height = img.height;
  const data = new ImageData(img.width, img.height);
  for (let i = 0, j = 0; j < img.data.length; i += 4, j += 3) {
    data.data[i] = img.data[j]; data.data[i + 1] = img.data[j + 1]; data.data[i + 2] = img.data[j + 2]; data.data[i + 3] = 255;
  }
  canvas.getContext("2d").putImageData(data, 0, 0);
}

async function choose(file) {
  if (!file || !file.type.startsWith("image/")) return;
  try {
    photo = await loadPhoto(file);
  } catch {
    $("card").replaceChildren(el("p", { className: "warn",
      textContent: lang === "es" ? "No pude abrir esa imagen." : "Could not open that image." }));
    return;
  }
  run();
}

// --- Identify and show ---------------------------------------------------------------------------
async function run() {
  if (!photo) return;
  if (busy) { again = true; return; }
  busy = true;
  $("results").setAttribute("aria-busy", "true");
  $("thinking").hidden = false;
  try {
    const region = $("region").value, month = $("month").value;
    const lat = region !== UNKNOWN ? REGIONS[region] : photo.lat;
    const mon = month !== UNKNOWN ? Number(month) : photo.month;
    const started = performance.now();
    const res = await identify(runModel, photo.img, meta, prior, lat, mon);
    show(res, { region, month, lat, mon, seconds: (performance.now() - started) / 1000 });
  } catch (e) {
    console.error(e);
    $("card").replaceChildren(el("p", { className: "warn", textContent: lang === "es"
      ? "No se pudo cargar o correr el modelo. Revisa tu conexión y vuelve a intentar."
      : "Could not load or run the model. Check your connection and try again." }));
  } finally {
    busy = false;
    $("thinking").hidden = true;
    $("results").setAttribute("aria-busy", "false");
    if (again) { again = false; run(); }
  }
}

// Main name in the visitor's language, falling back to the other language, then the scientific name.
function mainName(s) {
  const other = lang === "es" ? "en" : "es";
  return s[`name_${lang}`] || s[`name_${other}`] || s.scientific_name;
}
function listName(s) {
  const main = mainName(s);
  return main === s.scientific_name ? main : `${main} · ${s.scientific_name}`;
}
const TOX_MARK = { deadly: "☠", toxic: "⚠", mild: "⚠", suspect: "⚠" };
// "Lazo 2016, Hongos de Chile: ... (2nd ed.), pp. 277, 284, 303: why" -> the citation, without the English "why".
const citation = (src) => (src.match(/^(.*?\bpp?\. [\d\s,–-]+(?:\([^)]*\))?)/) || [, src])[1].trim().replace(/,$/, "");

function warningBox(className, title, body, source) {
  const box = el("div", { className: `notice ${className}` });
  box.append(el("p", { className: "notice-title" }, title));
  if (body) box.append(el("p", { textContent: body }));
  if (source) box.append(el("p", { className: "small", textContent: t("source", { s: citation(source) }) }));
  return box;
}

function show(res, ctx) {
  const order = topK(res.probs, 5);
  $("top5").replaceChildren(...order.map((i) => {
    const s = species[meta.classes[i]], p = res.probs[i];
    const li = el("li");
    li.innerHTML = `<span class="name"></span><span class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></span><span class="p">${pct(p)}</span>`;
    li.querySelector(".name").textContent = (TOX_MARK[s.toxicity] ? `${TOX_MARK[s.toxicity]} ` : "") + listName(s);
    if (s.toxicity === "deadly") li.classList.add("deadly");
    return li;
  }));

  const bi = order[0], best = res.probs[bi];
  const s = species[meta.classes[bi]], other = lang === "es" ? "en" : "es";
  const card = el("div");

  // 1. Deadly species anywhere in the top 3, with or without the prior: the loudest warning, first.
  const deadly = deadlyInTop([res.probs, res.imageProbs], meta.classes, species);
  if (deadly.length) {
    const names = deadly.map((i) => `${listName(species[meta.classes[i]])} (${pct(res.probs[i])})`).join(", ");
    const box = el("div", { className: "notice danger", role: "alert" });
    box.innerHTML = `<p>${md(t("danger", { names }))}</p><p>${md(t("danger_eaten"))}</p>`;
    card.append(box);
  }
  // 2. Not sure.
  if (best < NOT_SURE) {
    const warn = el("div", { className: "notice" });
    warn.innerHTML = md(t("not_sure", { n: meta.classes.length }));
    card.append(warn);
  }

  // 3. The top guess.
  const sub = el("p", { className: "sub" }, el("em", { textContent: s.scientific_name }));
  const alt = s[`name_${other}`];
  sub.append(`${alt && alt !== mainName(s) ? ` · ${alt}` : ""} · ${t("confidence", { p: pct(best) })}`);
  card.append(el("h2", { textContent: mainName(s) }), sub);

  // 4. Its own warnings, each with its source; never a statement that it is safe.
  if (s.toxicity) card.append(warningBox(`tox-${s.toxicity}`, t(`tox_${s.toxicity}`), "", s.toxicity_source));
  if (s[`lookalike_${lang}`] || s[`lookalike_${other}`]) {
    card.append(warningBox("lookalike", t("lookalike"), s[`lookalike_${lang}`] || s[`lookalike_${other}`], s.lookalike_source));
  }
  if (!s.toxicity) card.append(el("p", { className: "small muted", textContent: t("tox_none") }));

  const tags = [];
  if (["endemic", "native", "introduced"].includes(s.establishment_chile)) tags.push(t(s.establishment_chile).replace(/\*\*/g, ""));
  if (s.iucn_status) tags.push(t("iucn", { s: TEXT[lang].status[s.iucn_status] ?? s.iucn_status }));
  if (s.chile_status) tags.push(t("chile_status", { s: TEXT[lang].status[s.chile_status] ?? s.chile_status }));
  if (s.name_mapuche) tags.push(t("mapuche", { s: s.name_mapuche }));
  const substrate = s[`substrate_${lang}`] || s[`substrate_${other}`];
  if (substrate) tags.push(t("substrate", { s: substrate }));
  if (s.fruiting_months) {
    tags.push(t("fruiting", { s: s.fruiting_months.split(",").map((m) => TEXT[lang].months[Number(m) - 1]).join(", ") }));
  }
  if (tags.length) card.append(el("ul", { className: "tags" }, ...tags.map((x) => el("li", { textContent: x }))));

  let fact = s[`fact_${lang}`], note = "";
  if (!fact) { fact = s[`summary_${lang}`]; note = t("from_wikipedia"); }
  if (!fact) { fact = s[`fact_${other}`] || s[`summary_${other}`]; note = t("other_language"); }
  if (fact) {
    card.append(el("p", { textContent: wholeSentences(fact, 450) }));
    if (note) card.append(el("p", { className: "muted small", textContent: note }));
  }
  if (s.inat_url) {
    card.append(el("p", { className: "links" }, el("a", { href: s.inat_url, textContent: t("inat"), target: "_blank", rel: "noopener" })));
  }
  $("card").replaceChildren(card);

  // Hidden until this species' photo has loaded, so the previous species' photo is never shown beside it.
  $("media").hidden = !s.photo_url;
  const ref = $("ref-photo");
  if (s.photo_url && !(ref.src === s.photo_url && ref.complete)) {
    ref.style.visibility = "hidden";
    ref.onload = () => { ref.style.visibility = ""; };
    ref.src = s.photo_url;
  }
  ref.alt = mainName(s);

  const used = [];
  if (ctx.lat != null) used.push(ctx.region !== UNKNOWN ? t("u_region") : t("u_gps"));
  if (ctx.mon != null) used.push(ctx.month !== UNKNOWN ? t("u_month") : t("u_date"));
  const credits = [used.length ? t("used", { what: used.join(t("and")) }) : t("photo_only")];
  if (s.photo_attribution) credits.push(t("ref_credit", { s: s.photo_attribution }));
  $("credits").textContent = credits.join(" · ");
  $("timing").textContent = (lang === "es" ? "Tiempo en tu dispositivo: " : "Time on your device: ")
    + `${ctx.seconds.toFixed(1)} s`;
  $("results").hidden = false;
}

// --- Wiring ---------------------------------------------------------------------------------
for (const b of document.querySelectorAll("[data-lang]")) b.addEventListener("click", () => { lang = b.dataset.lang; relabel(); });
$("file").addEventListener("change", (e) => choose(e.target.files[0]));
$("pick").addEventListener("click", () => $("file").click());
$("region").addEventListener("change", run);
$("month").addEventListener("change", run);
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); choose(e.dataTransfer.files[0]); });
document.addEventListener("paste", (e) => choose([...e.clipboardData.files].find((f) => f.type.startsWith("image/"))));

relabel();
// Start downloading the model while the visitor picks a photo.
session("classifier")
  .then(() => { document.body.dataset.ready = "1"; })  // tests wait for this
  .catch(() => {});
